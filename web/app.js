const el = id => document.getElementById(id);
const form = el("profile");
const pct = n => (100*n).toFixed(1)+"%";
async function evaluate(){
  try{
    const res=await fetch("/api/evaluation");
    if(!res.ok) throw new Error("Could not load evaluation.");
    const d=await res.json();
    const selected=d.models.find(m=>m.selected);
    el("records").textContent=d.n_records.toLocaleString();
    el("test-records").textContent=d.test_records.toLocaleString();
    el("selected").textContent=d.selected_model;
    el("chosen").textContent=d.selected_model;
    el("auc").textContent=selected.roc_auc.toFixed(3);
    el("f1").textContent=selected.f1.toFixed(3);
    const alt=d.alternative_threshold;
    el("threshold-study").textContent="Threshold study (training-only selection): at "+alt.threshold.toFixed(2)+", test recall rises to "+pct(alt.test_recall)+" from "+pct(selected.recall)+", while precision falls to "+pct(alt.test_precision)+" from "+pct(selected.precision)+". F1 = "+alt.test_f1.toFixed(3)+".";
    d.models.forEach(model=>{
      const row=document.createElement("tr");
      if(model.selected) row.className="selected";
      [model.model+(model.selected?" ✓":""),...["cv_roc_auc","accuracy","precision","recall","f1","roc_auc"].map(k=>model[k].toFixed(3))].forEach(v=>{
        const td=document.createElement("td");td.textContent=v;row.append(td);
      });
      el("metrics").append(row);
    });
  } catch(e){el("error").textContent=e.message;}
}
async function predict(){
  el("error").textContent="";
  const btn=form.querySelector("button[type=submit]");
  btn.disabled=true;
  try{
    const payload=Object.fromEntries(Array.from(new FormData(form),([k,v])=>[k,Number(v)]));
    const res=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const d=await res.json();
    if(!res.ok) throw new Error(d.error||"Prediction failed");
    el("probability").textContent=pct(d.probability);
    el("fill").style.width=pct(d.probability);
    el("classification").textContent="Simulated class: "+(d.classification?"Delinquency":"No delinquency")+" (threshold "+pct(d.threshold)+")";
    el("dti").textContent=pct(d.derived.debt_to_income);
    el("util").textContent=pct(d.derived.credit_utilization);
    el("savings-ratio").textContent=d.derived.savings_to_income.toFixed(2)+"×";
    el("payment-rate").textContent=pct(d.derived.payment_issue_rate);
    el("outside").hidden=!d.out_of_range;
    el("outside").textContent=d.out_of_range?"One or more values fall outside the broad simulated training domain; the output is especially unreliable.":"";
  }catch(e){el("error").textContent=e.message;el("probability").textContent="—";el("fill").style.width="0%";el("classification").textContent="No current prediction.";["dti","util","savings-ratio","payment-rate"].forEach(id=>el(id).textContent="—");el("outside").hidden=true;}
  finally{btn.disabled=false;}
}
form.addEventListener("submit",e=>{e.preventDefault();predict();});
el("reset").addEventListener("click",()=>{form.reset();predict();});
evaluate();
predict();
