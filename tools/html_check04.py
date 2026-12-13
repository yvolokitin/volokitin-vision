"""Optional local Chrome smoke test. Use a disposable profile with networking disabled."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import sys
import json

root = Path(sys.argv[1]).resolve()
chrome = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
script = """
function check04(value,msg){if(!value)throw Error(msg)}
check04(nMarks===89&&nWeak===65&&d.frames.length===175&&groups.length===4,'inputs');
check04(d.frames.every(f=>f.photo.startsWith('data:image/')&&Object.keys(f.results).length===14),'data');
check04($('scores').children.length===2&&$('speedRows').children.length===5&&$('batchRows').children.length===5,'tables');
$('b8').click();
check04($('metricsRows').children.length===5,'B=8');
$('b1').click();
check04($('metricsRows').children.length===9,'B=1');
choosePair('pilot02:8','pilot04:8',false);
jump('','strong','changed',false);
check04(!subset.length,'strong');
jump('','weak','',false);
check04(subset.length===65&&$('groupRows').children.length===7,'weak');
let old04=index;
$('next').click();
check04(index===(old04+1)%65,'navigation');
$('prev').click();
check04(index===old04,'back');
jump('','weak','mark',false);
check04(sums(subset).marks===89,'89');
$('windows').click();
check04($('scene0').querySelectorAll('g text').length===6&&$('scene1').querySelectorAll('g text').length===6,'windows');
$('tags').children[0].click();
check04(zoom===4&&$('scene0').getAttribute('viewBox')===$('scene1').getAttribute('viewBox'),'zoom');
$('fit').click();
check04(zoom===1,'fit');
for (const g of groups){
 jump(g,'','',false);
 check04(subset.length>0&&subset.every(x=>x.f.group===g),'group');
}
choosePair('grid:1','pilot04:1',false);
check04(subset.length===175&&$('scene0').querySelectorAll('g text').length===15,'pair');
document.documentElement.innerHTML='<body>VV04_BROWSER_PASS</body>';
"""
with TemporaryDirectory(dir=root / "cache") as tmp, (root / "logs/chrome.log").open("w") as log:
    base = [chrome, "--headless=new", "--disable-background-networking", "--no-first-run",
            "--disable-gpu", "--no-default-browser-check", "--disable-extensions",
            "--disable-sync", "--host-resolver-rules=MAP * ~NOTFOUND", "--hide-scrollbars",
            "--window-size=1520,1140", "--virtual-time-budget=2000"]
    def run(name, options, path):
        return subprocess.run(base + ["--user-data-dir="+str(Path(tmp)/name), *options, path.as_uri()],
                              check=True, stdout=subprocess.PIPE, stderr=log, timeout=90).stdout
    page = root / "index.html"
    raw = page.read_text()
    assert raw.count("</script>") == 1
    trial = Path(tmp) / "checks.html"
    trial.write_text(raw.replace("</script>", script + "</script>"))
    result = run("tests", ["--dump-dom"], trial)
    if b"<body>VV04_BROWSER_PASS</body>" not in result or len(result)>256:
        raise RuntimeError("Browser smoke check failed")
    for section, suffix in (("", ""), ("#examples", "-pair")):
        shot = root / ("logs/report"+suffix+".png")
        if section:
            trial.write_text(raw.replace("</script>", "document.querySelector('main').prepend($('examples'));jump('','weak','mark',false);</script>"))
        run("shot"+suffix, ["--screenshot="+str(shot)], trial if section else page)
        assert shot.stat().st_size>100000
print(json.dumps(dict(browser="Chrome", frames=175, methods=14, groups=4, original_misses=89,
                      checks="tables, batches, pairs, groups, branches, navigation, windows, GT, zoom", ok=True)))
