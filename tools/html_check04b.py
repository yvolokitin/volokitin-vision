"""Optional local smoke test of every view in the completed comparison."""
from pathlib import Path
import tempfile,subprocess,sys,json,os

root = Path(sys.argv[1]).resolve()
chrome = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
page = root / "index.html"
checks = """
function assert04b(ok,msg){if(!ok)throw Error(msg)}
assert04b(slices.length===9&&$('scope').options.length===9,'all subsets');
let views=0;
for(let j=0;j<slices.length;j++){
 $('scope').selectedIndex=j;
 $('scope').onchange();
 const modes=slices[j].modes;
 assert04b(Object.keys(modes).length===22,'mode count');
 for(const b of [8,15]){
  $('b'+b).click();
  const base=modes['main:grid:'+b];
  assert04b($('baseline').textContent.includes(fmt(base.mean_ms)+' мс'),'baseline');
  for(const name of ['support','strict','edge','control']){
   $('filter').value=name;
   $('filter').onchange();
   assert04b($('bars').children.length===4&&$('pairs').children.length===3&&
            $('costs').children.length===13&&$('raw').children.length===22,'tables');
   const p=get(modes,'pilot04',name),s=get(modes,'six',name);
   assert04b($('pairs').lastElementChild.children[5].textContent===delta(p.tp-s.tp,0),'delta TP');
   assert04b($('bars').lastElementChild.children[1].textContent===ratio(base.mean_ms/p.mean_ms),'speed');
   assert04b(document.querySelectorAll('tr.reference').length===1,'highlight');
   assert04b(!document.body.innerText.match(/NaN|undefined|Infinity/),'values');
   views++;
  }
 }
}
document.documentElement.innerHTML='<body>VV04B_OK_'+views+'</body>';
"""
with tempfile.TemporaryDirectory(dir=root / "cache") as tmp,(root / "logs/chrome.log").open("w") as log:
    base = [chrome, "--headless=new", "--disable-background-networking", "--no-first-run",
            "--disable-gpu", "--no-default-browser-check", "--disable-extensions",
            "--disable-sync", "--host-resolver-rules=MAP * ~NOTFOUND", "--hide-scrollbars",
            "--window-size=1460,1170", "--virtual-time-budget=2000"]
    def run(name, opts, path):
        return subprocess.run(base+["--user-data-dir="+str(Path(tmp)/name),*opts,path.as_uri()],
                              check=True,stdout=subprocess.PIPE,stderr=log,timeout=60).stdout
    trial = Path(tmp)/"test.html"
    trial.write_text(page.read_text().replace("</script>",checks+"</script>"))
    result=run("tests",["--dump-dom"],trial)
    if b"<body>VV04B_OK_72</body>" not in result:raise RuntimeError('UI validation failed')
    shot=root/"logs/report.png"
    run("shot",["--screenshot="+str(shot)],page)
    assert shot.stat().st_size>50000
print(json.dumps(dict(browser='Chrome',slices=9,bases=2,filters=4,views=72,ok=True)))
