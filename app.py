"""Local-only educational demonstration. Start with python app.py."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import argparse
import json
import math
import joblib
import pandas as pd
from src.features import RAW_FEATURES, engineer_features

ROOT = Path(__file__).resolve().parent
# Load only the model artifact built and supplied with this project.
MODEL = joblib.load(ROOT / "outputs" / "credit_model.joblib")
EVALUATION = json.loads((ROOT/"outputs"/"evaluation.json").read_text())
LIMITS = {
    "monthly_income": (1, 10000000, False),
    "monthly_debt_payment": (0, 10000000, False),
    "credit_balance": (0, 100000000, False),
    "credit_limit": (1, 100000000, False),
    "savings": (0, 100000000, False),
    "late_payments_12m": (0, 12, True),
    "missed_payments_12m": (0, 12, True),
    "credit_history_months": (0, 720, True),
    "open_credit_accounts": (0, 100, True),
}

def predict(payload):
    if not isinstance(payload, dict) or set(payload) != set(RAW_FEATURES):
        raise ValueError("Submit all nine financial fields and no additional fields.")
    values = {}
    for field, (lo,hi,integer) in LIMITS.items():
        value = payload[field]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError(f"{field}: enter a finite number.")
        if not lo <= value <= hi or (integer and value != int(value)):
            raise ValueError(f"{field}: enter {'an integer' if integer else 'a number'} from {lo} to {hi}.")
        values[field] = value
    if values["late_payments_12m"]+values["missed_payments_12m"] > 12:
        raise ValueError("Late and missed payment counts combined must not exceed 12.")
    x = pd.DataFrame([values])
    probability = float(MODEL["pipeline"].predict_proba(x)[0,1])
    engineered=engineer_features(x).iloc[0]
    # Mark examples beyond the broad simulated training domain.
    outside = (not 15000<=values["monthly_income"]<=350000
               or not 10000<=values["credit_limit"]<=1500000
               or not 6<=values["credit_history_months"]<=240
               or not 1<=values["open_credit_accounts"]<=15
               or values["savings"]>2000000
               or engineered["debt_to_income"]>1.06
               or engineered["credit_utilization"]>1.21)
    return {"probability":probability,
            "classification":int(probability>=MODEL["threshold"]),
            "threshold":MODEL["threshold"], "model":MODEL["model_name"],
            "out_of_range":bool(outside),
            "derived":{key:float(engineered[key]) for key in
                       ["debt_to_income","credit_utilization","savings_to_income",
                        "payment_issue_rate","credit_history_years"]}}

class Handler(BaseHTTPRequestHandler):
    def respond(self,status,body,content_type):
        self.send_response(status)
        self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self,status,value):
        self.respond(status,json.dumps(value,allow_nan=False).encode(),"application/json; charset=utf-8")

    def do_GET(self):
        assets = {
            "/":("web/index.html","text/html; charset=utf-8"),
            "/style.css":("web/style.css","text/css; charset=utf-8"),
            "/app.js":("web/app.js","application/javascript; charset=utf-8"),
            "/roc_curves.png":("outputs/roc_curves.png","image/png"),
            "/model_comparison.png":("outputs/model_comparison.png","image/png"),
            "/confusion_matrix.png":("outputs/confusion_matrix.png","image/png"),
            "/data_exploration.png":("outputs/data_exploration.png","image/png"),
        }
        if self.path=="/api/evaluation":
            return self.json(200,EVALUATION)
        if self.path in assets:
            path,mime=assets[self.path]
            return self.respond(200,(ROOT/path).read_bytes(),mime)
        self.json(404,{"error":"Not found"})

    def do_POST(self):
        if self.path!="/api/predict":
            return self.json(404,{"error":"Not found"})
        try:
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=8192:
                raise ValueError("Invalid request size.")
            result=predict(json.loads(self.rfile.read(length)))
            return self.json(200,result)
        except (ValueError, TypeError, OverflowError, UnicodeError) as exc:
            return self.json(400,{"error":str(exc)})

    # Do not log submitted financial inputs; the local app stores no submissions.
    def log_message(self,*args):
        pass

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8000)
    args=parser.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    print(f"Credit scoring lab · http://127.0.0.1:{args.port}",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
