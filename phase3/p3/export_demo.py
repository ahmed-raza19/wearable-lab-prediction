"""Export aggregate results to a self-contained demo page. Run from phase3/."""
import json
import os
import pandas as pd

BASE = os.path.join(os.path.dirname(__file__), "..")
DAYS = {
    "cgmacros": {"1": {"early": [1], "mid": [3], "late": [5]},
                 "2": {"early": [1, 2], "spaced": [1, 5], "late": [4, 5]},
                 "3": {"early": [1, 2, 3], "spaced": [1, 3, 5], "late": [3, 4, 5]},
                 "5": {"unweighted": [1, 2, 3, 4, 5], "weighted": [1, 2, 3, 4, 5]}},
    "bigideas": {"1": {"early": [1], "late": [3]},
                 "2": {"early": [1, 2], "spaced": [1, 3], "late": [2, 3]}},
}
LIMITS = ("Limitations: about 10 days per person, so spaced means spread over 5 days; "
          "spaced needs a longer deployment than early (sensor off and on, or worn longer); "
          "the hypothesis came from drift seen in these same datasets, so this is not an "
          "independent confirmation; CGM values are not lab glucose; small samples.")


def main():
    res = pd.read_csv(os.path.join(BASE, "results", "results.csv"))
    comp = pd.read_csv(os.path.join(BASE, "results", "comparisons.csv"))
    data = {"results": res.round(3).to_dict("records"),
            "comparisons": comp.where(pd.notna(comp), None).round(4).to_dict("records"),
            "days": DAYS, "limits": LIMITS}
    html = TEMPLATE.replace("__DATA__", json.dumps(data))
    out = os.path.join(BASE, "demo")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "index.html"), "w") as f:
        f.write(html)
    print("demo/index.html", len(html), "bytes; aggregate rows", len(data["results"]))


TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibration schedule demo</title>
<style>body{font-family:system-ui,sans-serif;margin:16px;max-width:760px}
select{margin:4px;padding:6px}table{border-collapse:collapse;width:100%}
td,th{border:1px solid #ccc;padding:6px;text-align:left;font-size:14px}
@media(max-width:480px){td,th{font-size:12px;padding:4px}}</style></head><body>
<h1>Does the timing of calibration days matter?</h1>
<p>Same k calibration days, same estimator, same test days; only which days change.</p>
<label>Dataset <select id="ds"><option>cgmacros</option><option>bigideas</option></select></label>
<label>Target <select id="tg"><option>GLU</option><option>MEAN24</option><option>SD24</option></select></label>
<label>k <select id="k"></select></label>
<p id="note"></p><div id="out"></div><div id="verdict"></div><p id="limits"></p>
<script>
const D=__DATA__;
const $=id=>document.getElementById(id);
function ks(){const s=[...new Set(D.results.filter(r=>r.dataset===$('ds').value).map(r=>r.k))];
 $('k').innerHTML=s.map(k=>`<option>${k}</option>`).join('');}
function render(){const ds=$('ds').value,tg=$('tg').value,k=+$('k').value;
 $('note').textContent=ds==='bigideas'?'BIG IDEAs: exploratory (differences and intervals, no P values).':'';
 const rows=D.results.filter(r=>r.dataset===ds&&r.target===tg&&r.k===k);
 $('out').innerHTML='<table><tr><th>Schedule</th><th>Calibration visits</th><th>RMSE mg/dL [95% CI]</th><th>People / test days</th></tr>'+
  rows.map(r=>`<tr><td>${r.schedule}</td><td>${(D.days[ds][k]||{})[r.schedule]||''}</td><td>${r.RMSE} [${r.RMSE_ci_low}, ${r.RMSE_ci_high}]</td><td>${r.n_people} / ${r.n_test}</td></tr>`).join('')+'</table>';
 const cs=D.comparisons.filter(c=>c.dataset===ds&&c.target===tg&&c.k===k);
 $('verdict').innerHTML='<h2>Comparisons</h2>'+(cs.length?cs.map(c=>`<p>${c.hypothesis}: ${c.first} - ${c.second} = ${c.diff_RMSE} mg/dL [${c.ci_low}, ${c.ci_high}]`+(c.p_holm!=null?`, Holm P=${c.p_holm}`:'')+` - <b>${c.verdict}</b></p>`).join(''):'<p>None.</p>');
 $('limits').textContent=D.limits;}
['ds','tg','k'].forEach(id=>$(id).addEventListener('change',()=>{if(id==='ds')ks();render();}));
ks();render();
</script></body></html>"""

if __name__ == "__main__":
    main()
