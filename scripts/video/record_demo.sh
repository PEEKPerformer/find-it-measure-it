#!/bin/bash
# Re-record the two demo clips used as real footage in the video, and split them into frames.
#
#   .venv/bin/python -I scripts/demo/serve.py --port 8765 &     # the demo must be running
#   bash scripts/video/record_demo.sh
#
# Writes outputs/video/clips/{a,b}.mp4 and frame folders fa/, fb/ (not tracked: sponsor images).
# The scene timing in video.js (DEMO_MAP, HEIGHT_MAP) assumes the event times printed below stay
# within about half a second of: typing 2.4-5.2 s, Plan 6.0, AFM hidden 10.3, Reveal 15.1 (clip a);
# BSD height 2.0, AFM 5.5, Vendor 8.9 (clip b). If they drift, edit those two tables.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/outputs/video/clips"; mkdir -p "$OUT"
URL="${DEMO_URL:-http://127.0.0.1:8765/}"
export AGENT_BROWSER_SESSION=fimivid
ab() { agent-browser "$@" >/dev/null 2>&1; }
now() { python3 -c "import time;print(f'{time.time():.2f}')"; }
ev() { python3 -c "import time;print(f'  $1 {time.time()-$T0:.2f}')"; }

ab set viewport 1920 1080
# ---- clip a: type the sponsor's request, plan, hide the AFM, reveal it (brass)
ab open "$URL"; ab wait 3000
ab eval "document.querySelector('#req').value=''"
T0=$(now); agent-browser record start "$OUT/a.mp4" --cursor | tail -1
ab wait 1200; ab mouse move 700 88; ab wait 400; ab click "#req"; ev typing_start
ab eval "(async()=>{const t='Find Cu-rich regions with notable surface relief and recommend where to measure roughness';const i=document.querySelector('#req');i.focus();for(const c of t){i.value+=c;i.dispatchEvent(new Event('input',{bubbles:true}));await new Promise(r=>setTimeout(r,28));}})()"; ev typing_end
ab wait 500
ab eval "const b=document.querySelector('#budget');b.value=[...b.options].find(o=>/20/.test(o.textContent)).value;b.dispatchEvent(new Event('change',{bubbles:true}))"
ab click "#go"; ev plan_click; ab wait 4000
ab find text "AFM hidden (retrospective test)" click; ev hidden_click; ab wait 4500
ab find text "Reveal AFM" click; ev reveal_click; ab wait 4000
agent-browser record stop | tail -1

# ---- clip b: our BSD height, the AFM and the vendor's height on the fine polymer field
ab open "$URL"; ab wait 2500; ab find text "Polymer, fine" click; ab wait 2500
T0=$(now); agent-browser record start "$OUT/b.mp4" --cursor | tail -1
ab wait 1500; ab find text "BSD height (ours)" click; ev bsd; ab wait 3000
ab find text "AFM height" click; ev afm; ab wait 3000
ab find text "Vendor height" click; ev vendor; ab wait 3000
ab find text "BSD height (ours)" click; ab wait 2000
ab find text "AFM height" click; ab wait 2500
agent-browser record stop | tail -1
ab close

for c in a b; do
  rm -rf "$OUT/f$c"; mkdir -p "$OUT/f$c"
  ffmpeg -v error -y -i "$OUT/$c.mp4" -q:v 2 "$OUT/f$c/%04d.jpg"
  echo "clip $c: $(ls "$OUT/f$c" | wc -l | tr -d ' ') frames"
done
