"""Run from repo root. Default: traffic smoke test. --run: ONNX rollout and rollback."""
import argparse, base64, collections, json, math, subprocess, threading, time
from pathlib import Path

K = ["kubectl", "--context", "kind-ml-inference", "-n", "default"]
D = "deployment/ml-inference"
IMAGE = "ml-inference:async-v1"
CLIENT = r'''
import sys, json, time, http.client, base64
image = base64.b64decode(sys.stdin.readline())
body = (b'--img\r\nContent-Disposition: form-data; name="file"; filename="dog2.jpg"\r\n'
        b'Content-Type: image/jpeg\r\n\r\n'+image+b'\r\n--img--\r\n')
for i in range(20000):
    c=http.client.HTTPConnection("ml-inference",80,timeout=4)
    row={"ok":False}
    start=time.monotonic()
    try:
        c.request("POST","/predict",body,{"Content-Type":"multipart/form-data; boundary=img","Connection":"close"})
        r=c.getresponse()
        row.update(status=r.status,pod=r.getheader("X-Pod-Name"))
        data=json.loads(r.read())
        row["predictions"]=data["predictions"]
        row["ok"]=bool(r.status==200 and row["pod"] and [x["Class"] for x in row["predictions"]]==["German shepherd","bloodhound","Tibetan mastiff"])
    except Exception as e:
        row["error"]=str(e)
    finally:
        c.close()
    row["ms"]=round(1000*(time.monotonic()-start),3)
    print(json.dumps(row),flush=True)
'''

def k(*args,timeout=20):
    return subprocess.check_output(K+list(args),text=True,timeout=timeout).strip()

def state():
    d=json.loads(k("get",D,"-o","json"))
    c=d["spec"]["template"]["spec"]["containers"][0]
    if c["image"]!=IMAGE or c["name"]!="inference" or d["spec"]["replicas"]!=2:
        raise RuntimeError("Unexpected deployment configuration")
    runtime=next(x["value"] for x in c["env"] if x["name"]=="INFERENCE_RUNTIME")
    return d["metadata"]["annotations"]["deployment.kubernetes.io/revision"],runtime

def endpoints():
    items=json.loads(k("get","endpointslices","-l","kubernetes.io/service-name=ml-inference","-o","json"))["items"]
    return {e["targetRef"]["name"] for s in items for e in s["endpoints"] if e["conditions"].get("ready")}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    run=parser.parse_args().run
    k("rollout","status",D,"--timeout=10s")
    rev,runtime=state()
    old=endpoints()
    if runtime!="pytorch" or len(old)!=2:
        raise SystemExit("Expected two ready PyTorch endpoints")
    print("Starting revision",rev,sorted(old),flush=True)
    image=base64.b64encode(Path("images/dog2.jpg").read_bytes()).decode()
    folder=Path("benchmarks/reports/rollout")
    folder.mkdir(parents=True,exist_ok=True)
    name="rollout-client-"+str(time.time_ns())
    path=folder/(name+".json")
    rows=[]
    report=dict(revision=rev,initial=sorted(old),requests=rows,run=run)
    phase="baseline"
    def collect():
        for line in proc.stdout:
            rows.append(dict(json.loads(line),phase=phase,received=time.time()))
    def verify():
        targets=endpoints()
        if len(targets)!=2:
            raise RuntimeError("Expected two ready endpoints")
        report[phase+"_pods"]=sorted(targets)
        begin=len(rows)
        deadline=time.monotonic()+25
        while time.monotonic()<deadline:
            group=rows[begin:]
            if len(group)>=25 and targets.issubset({r.get("pod") for r in group if r["ok"]}):
                return
            if proc.poll() is not None:
                break
            time.sleep(.1)
        raise RuntimeError("Could not verify both endpoints in "+phase)
    def change(*args):
        start=time.monotonic()
        print(k(*args),flush=True)
        print(k("rollout","status",D,"--timeout=180s",timeout=195),flush=True)
        report[phase+"_seconds"]=round(time.monotonic()-start,3)
        print(phase,report[phase+"_seconds"],"s",flush=True)
    k("run",name,"--image="+IMAGE,"--image-pull-policy=Never","--restart=Never",
      '--overrides={"spec":{"automountServiceAccountToken":false,"activeDeadlineSeconds":600}}',
      "--command","--","sleep","590")
    proc=None
    try:
        k("wait","--for=condition=Ready","pod/"+name,"--timeout=60s",timeout=70)
        proc=subprocess.Popen(K+["exec","-i",name,"--","python","-u","-c",CLIENT],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        proc.stdin.write(image+"\n")
        proc.stdin.close()
        thread=threading.Thread(target=collect,daemon=True)
        thread.start()
        verify()
        if run:
            if not all(r["ok"] for r in rows) or state()!=(rev,"pytorch"):
                raise RuntimeError("Baseline failed or deployment changed")
            try:
                phase="rollout"
                change("set","env",D,"INFERENCE_RUNTIME=onnx")
                if state()[1]!="onnx":
                    raise RuntimeError("Unexpected runtime")
                phase="onnx"
                verify()
            finally:
                if state()[1]=="onnx":
                    phase="rollback"
                    change("rollout","undo",D,"--to-revision="+rev)
            phase="restored"
            if state()[1]!="pytorch":
                raise RuntimeError("Check rollback manually")
            verify()
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)
            if 'thread' in locals():
                thread.join(timeout=3)
        path.write_text(json.dumps(report,indent=2))
        print("Report",path)
        for label in dict.fromkeys(r["phase"] for r in rows):
            group=[r for r in rows if r["phase"]==label]
            times=sorted(r["ms"] for r in group if r["ok"])
            print(label,len(times),"/",len(group),"successful, p95 ms",
                  times[math.ceil(.95*len(times))-1] if times else None,
                  dict(collections.Counter(r.get("pod") for r in group)))
        k("delete","pod",name,"--wait=false","--ignore-not-found")
    if any(not r["ok"] for r in rows) or (run and not {"rollout","rollback"} <= {r["phase"] for r in rows}):
        raise SystemExit("Inspect failed requests or missing transition traffic")

if __name__=="__main__":
    main()
