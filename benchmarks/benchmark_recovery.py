"""Local kind only. Default is read-only. --run deletes one ready inference pod."""
import argparse
import base64
import collections
import json
import math
from pathlib import Path
import subprocess
import threading
import time

K = ["kubectl", "--context", "kind-ml-inference", "-n", "default"]
CLIENT = r'''
import base64,http.client,json,sys,time
data=base64.b64decode(sys.stdin.readline())
body=(b'--test\r\nContent-Disposition: form-data; name="file"; filename="dog2.jpg"\r\n'
      b'Content-Type: image/jpeg\r\n\r\n'+data+b'\r\n--test--\r\n')
for i in range(1500):
    c=http.client.HTTPConnection("ml-inference",80,timeout=3)
    t=time.monotonic()
    row={"pod":None,"ok":False}
    try:
        c.request("POST","/predict",body,{"Content-Type":"multipart/form-data; boundary=test","Connection":"close"})
        r=c.getresponse()
        row.update(status=r.status,pod=r.getheader("X-Pod-Name"))
        result=json.loads(r.read())
        row["ok"]=bool(r.status==200 and row["pod"] and result["predictions"][0]["Class"]=="German shepherd")
    except Exception as e:
        row["error"]=str(e)
    finally:
        c.close()
    row["ms"]=round((time.monotonic()-t)*1000,3)
    print(json.dumps(row),flush=True)
    if sys.stdin.readline().strip()!="go": break
'''

def get(*args):
    return json.loads(subprocess.check_output(K+["get",*args,"-o","json"],timeout=10))

def ready():
    items=get("endpointslices","-l","kubernetes.io/service-name=ml-inference")["items"]
    return {e["targetRef"]["name"] for s in items for e in s["endpoints"]
            if e["conditions"].get("ready") and not e["conditions"].get("terminating")}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",help="Gracefully delete one pod during traffic")
    args=parser.parse_args()
    dep=get("deployment","ml-inference")
    pods=ready()
    if dep["spec"]["replicas"]!=2 or dep["status"].get("readyReplicas")!=2 or len(pods)!=2:
        raise SystemExit("Need two ready inference replicas")
    survivor,victim=sorted(pods)
    for pod in pods:
        obj=get("pod",pod)
        if obj["metadata"]["labels"].get("app")!="ml-inference" or obj["spec"]["nodeName"]!="ml-inference-control-plane":
            raise SystemExit("Unexpected pod or node")
    print("Client:",survivor,"Deletion target:",victim,flush=True)
    if not args.run:
        print("Preflight only. No changes.")
        return
    image=base64.b64encode(Path("images/dog2.jpg").read_bytes()).decode()
    folder=Path("benchmarks/reports/recovery")
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{time.time_ns()}.jsonl"
    rows=[]
    events={}
    stop=threading.Event()
    def monitor():
        try:
            if ready()!=pods:
                raise RuntimeError("Endpoints changed before deletion")
            events["start"]=time.monotonic()
            subprocess.run(K+["delete","pod",victim,"--wait=false"],check=True,timeout=10)
            while not stop.is_set():
                current=ready()
                if len(current)==2 and survivor in current and victim not in current:
                    events["replacement"]=(current-pods).pop()
                    events["ready"]=time.monotonic()
                    return
                if time.monotonic()-events["start"]>120:
                    raise TimeoutError("Recovery exceeded 120 seconds")
                stop.wait(.4)
        except Exception as exc:
            events["error"]=str(exc)
    worker=threading.Thread(target=monitor)
    with path.open("x") as out, subprocess.Popen(K+["exec","-i",survivor,"--","python","-u","-c",CLIENT],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        try:
            proc.stdin.write(image+"\n")
            proc.stdin.flush()
            for line in proc.stdout:
                row=json.loads(line)
                now=time.monotonic()
                phase="before" if "start" not in events else "after" if "ready" in events else "during"
                row.update(phase=phase,received=now)
                rows.append(row)
                print(json.dumps(row),file=out,flush=True)
                if len(rows)==25:
                    if not all(r["ok"] for r in rows) or {r["pod"] for r in rows}!=pods:
                        raise SystemExit("Preflight traffic failed. No pod deleted.")
                    worker.start()
                if "error" in events or ("ready" in events and now-events["ready"]>=8):
                    break
                proc.stdin.write("go\n")
                proc.stdin.flush()
        finally:
            stop.set()
            proc.stdin.close()
            if worker.ident is not None:
                worker.join()
            print(json.dumps({"events":events,"victim":victim,"client":survivor}),file=out)
    print("Report:",path)
    for phase in ("before","during","after"):
        group=[r for r in rows if r["phase"]==phase]
        ok=[r for r in group if r["ok"]]
        times=sorted(r["ms"] for r in ok)
        print(phase,len(ok),"/",len(group),"successful, p95 ms",
              times[math.ceil(.95*len(times))-1] if times else None,dict(collections.Counter(r["pod"] for r in ok)))
    if "ready" not in events or proc.returncode:
        raise SystemExit(events.get("error","Incomplete experiment"))
    print("Two ready endpoints observed after %.2f s"%(events["ready"]-events["start"]))
    hits=[r for r in rows if r["ok"] and r["pod"]==events["replacement"]]
    if not hits:
        raise SystemExit("Replacement received no verified traffic")
    print("First verified replacement response after %.2f s"%(hits[0]["received"]-events["start"]))
    print("Failed requests:",sum(not r["ok"] for r in rows),"of",len(rows))

if __name__=="__main__":
    main()
