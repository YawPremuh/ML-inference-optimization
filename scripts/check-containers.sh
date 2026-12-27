#!/usr/bin/env bash
set -euo pipefail
image=ml-inference:dual-runtime
test -r images/dog2.jpg || { echo "Run from the repository root"; exit 1; }
docker image inspect "$image" --format 'ID={{.Id}} architecture={{.Architecture}} inspect_bytes={{.Size}} user={{.Config.User}}'
docker info --format 'Storage: {{json .DriverStatus}}'
docker history --format '{{.Size}}' "$image" | python -c 'import sys,re
sizes={"B":1,"kB":1e3,"MB":1e6,"GB":1e9}
print("Approximate layer sum (GB):",round(sum(float(x)*sizes[u] for x,u in re.findall(r"([0-9.]+)(kB|MB|GB|B)",sys.stdin.read()))/1e9,3))'
tmp=$(mktemp -d)
id=''
cleanup() {
  if [[ -n "$id" ]]; then
    docker logs --tail 25 "$id" || true
    docker rm -f "$id" >/dev/null || true
  fi
  rm -f "$tmp"/{pytorch,onnx}.{json,headers}
  rmdir "$tmp" || true
}
trap cleanup EXIT
for backend in pytorch onnx; do
  id=$(docker run -d -p 127.0.0.1::8000 -e INFERENCE_RUNTIME="$backend" "$image")
  url="http://$(docker port "$id" 8000/tcp)"
  for attempt in {1..90}; do
    state=$(docker inspect --format '{{.State.Status}} {{.State.Health.Status}}' "$id")
    [[ "$state" == "running starting" ]] || break
    sleep 1
  done
  echo "$backend: $state"
  [[ "$state" == "running healthy" ]]
  uid_inside=$(docker exec "$id" id -u)
  echo "uid=$uid_inside"
  [[ "$uid_inside" == 10001 ]]
  curl -fsS --max-time 10 "$url/live"; echo
  curl -fsS --max-time 10 "$url/ready" | python -c 'import json,sys
r=json.load(sys.stdin); print(r)
assert r["status"]=="ready" and r["runtime"]=={"pytorch":"PyTorchRuntime","onnx":"ONNXRuntime"}[sys.argv[1]]' "$backend"
  curl -fsS --max-time 30 -D "$tmp/$backend.headers" -F file=@images/dog2.jpg "$url/predict" > "$tmp/$backend.json"
  grep -i '^server-timing:' "$tmp/$backend.headers"
  docker rm -f "$id" >/dev/null
  id=''
done
python - "$tmp" <<'PY'
from pathlib import Path
import json,sys
def load(name):
    p=json.loads((Path(sys.argv[1])/(name+".json")).read_text())["predictions"]
    print(name,p)
    assert len(p)==3 and p[0]["Class"]=="German shepherd"
    return p
a,b=load("pytorch"),load("onnx")
assert [x["Class"] for x in a]==[x["Class"] for x in b]
assert all(abs(x["Confidence"]-y["Confidence"])<=0.010001 for x,y in zip(a,b))
print("PASS: both runtime containers healthy, non-root, top 3 match")
PY
