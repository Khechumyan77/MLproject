#!/usr/bin/env python3
"""Local browser UI for the reviewed MLproject prediction CLI."""
import argparse
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from threading import Timer
import webbrowser

HTML = "<!doctype html>\n<html lang=\"hy\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n<title>EV • Գնի գնահատում</title>\n<style>\n:root{color-scheme:light;--ink:#142629;--muted:#52666a;--teal:#075b54;--line:#ccd9d6;--soft:#edf7f3}*{box-sizing:border-box}\nbody{margin:0;background:#f3f6f5;color:var(--ink);font:16px/1.55 system-ui,sans-serif}\nmain{max-width:920px;margin:auto;padding:clamp(1.2rem,5vw,4rem) 1.2rem}\n.eyebrow{font-size:.8rem;color:var(--teal);font-weight:700;letter-spacing:.05em}h1{line-height:1.1;font-size:clamp(1.95rem,5vw,3.45rem);margin:.5rem 0}.intro{max-width:64ch;color:var(--muted);margin-bottom:1.6rem}\n.panel{background:white;border:1px solid var(--line);border-radius:1rem;padding:clamp(1rem,4vw,2rem)}\nform{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}\nlabel{display:grid;gap:.3rem;font-weight:650;font-size:.92rem}input,select,button{font:inherit}input,select{border:1px solid #91a6a3;border-radius:.5rem;background:white;color:var(--ink);width:100%;padding:.62rem .7rem;min-height:2.85rem}\n.actions{grid-column:1/-1;display:flex;gap:.7rem;flex-wrap:wrap;margin-top:.3rem}button{border:1px solid var(--teal);border-radius:.5rem;background:var(--teal);color:white;padding:.62rem 1rem;cursor:pointer;font-weight:650}button.secondary{background:white;color:var(--teal)}button:disabled{opacity:.65;cursor:wait}\n:focus-visible{outline:3px solid #119382;outline-offset:2px}\n.result{margin-top:1rem;background:var(--soft);border-radius:.7rem;padding:.8rem 1rem}\n.result:empty{display:none}.result.error{background:#fff2ef;color:#8f2319}.price{display:block;font-size:clamp(1.5rem,5vw,2.35rem);font-weight:750;letter-spacing:-.02em}\nfooter{font-size:.875rem;color:var(--muted);margin-top:1rem}\n@media(max-width:580px){form{grid-template-columns:minmax(0,1fr)}}\n</style>\n</head>\n<body>\n<main>\n<header><div class=\"eyebrow\">USED EV PRICE PREDICTION · RANDOM FOREST</div>\n<h1>Էլեկտրամեքենայի գնի գնահատում</h1>\n<p class=\"intro\">Մուտքագրիր օգտագործված մեքենայի տվյալները։ Գինը հաշվարկվում է քո ML նախագծի արդեն ուսուցված մոդելով։</p></header>\n<section class=\"panel\" aria-label=\"Մեքենայի տվյալներ\">\n<form id=\"form\">\n<label>Մակնիշ<input name=\"make\" placeholder=\"TESLA\" maxlength=\"80\" required></label>\n<label>Մոդել<input name=\"model\" placeholder=\"MODEL 3\" maxlength=\"120\" required></label>\n<label>Շարժիչի տեսակ<select name=\"powertrain\"><option value=\"BEV\">BEV · լիովին էլեկտրական</option><option value=\"PHEV\">PHEV · լիցքավորվող հիբրիդ</option></select></label>\n<label>Մոդելային տարի<input name=\"year\" type=\"number\" placeholder=\"2021\" min=\"1990\" max=\"2100\" step=\"1\" required></label>\n<label>Վազք (մղոն, եթե հայտնի է)<input name=\"mileage\" type=\"number\" placeholder=\"43000\" min=\"0\" max=\"1000000\" step=\"any\"></label>\n<label>Վաճառքի ամսաթիվ<input name=\"date\" type=\"date\" min=\"1990-01-01\" max=\"2100-12-31\" required></label>\n<div class=\"actions\"><button id=\"submit\" type=\"submit\">Գնահատել գինը</button><button class=\"secondary\" id=\"example\" type=\"button\">Լրացնել Tesla-ի օրինակը</button></div>\n</form>\n<div id=\"result\" class=\"result\" role=\"status\" aria-live=\"polite\"></div>\n</section>\n<footer>Մոդելը սովորել է Վաշինգտոն նահանգի գրանցված վաճառքներից։ Արդյունքը ԱՄՆ դոլարով գնահատական է, ոչ թե երաշխավորված կամ Հայաստանի շուկայի գին։ Տվյալները մնում են այս համակարգչում։</footer>\n</main>\n<script>\nconst form=document.querySelector('#form'), result=document.querySelector('#result'), submit=document.querySelector('#submit');\nfunction status(message,error=false){result.classList.toggle('error',error);result.textContent=message;}\ndocument.querySelector('#example').onclick=()=>{for(const [key,val] of Object.entries({make:'TESLA',model:'MODEL 3',powertrain:'BEV',year:2021,mileage:43000,date:'2026-10-15'}))form.elements.namedItem(key).value=val; status('');};\nform.addEventListener('submit',async ev=>{\nev.preventDefault(); submit.disabled=true; status('Հաշվարկվում է…');\ntry{\nconst response=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.fromEntries(new FormData(form)))});\nconst data=await response.json();\nif(!response.ok) throw new Error(data.error || 'Չհաջողվեց գնահատել գինը։');\nstatus('Գնահատված վաճառքի գին');\nconst price=document.createElement('strong');price.className='price';price.textContent=new Intl.NumberFormat('en-US',{style:'currency',currency:'USD'}).format(data.price)+' USD';result.append(price);\n}catch(e){status(e.message==='Failed to fetch'?'Տեղային էջի կապն ընդհատվեց։ Նորից բացիր ծրագիրը։':e.message,true);}\nfinally{submit.disabled=false;}\n});\n</script></body></html>"

PROJECT = Path(__file__).resolve().parent
CLI = PROJECT / 'predict.py'
MODEL = PROJECT / 'models' / 'best_model.joblib'
VENV = PROJECT / '.venv' / 'bin' / 'python'
PYTHON = VENV if VENV.is_file() else Path(sys.executable)
PRICE = re.compile(r'^Estimated sale price:\s*\$([\d,]+\.\d{2})\s+USD\s*$', re.M)


def clean_text(value, max_len):
    if not isinstance(value, str):
        raise ValueError
    value = value.strip()
    if not value or len(value) > max_len or not value[0].isalnum() or any(not c.isprintable() for c in value):
        raise ValueError
    return value


def vehicle_args(data):
    if not isinstance(data, dict):
        raise ValueError
    make = clean_text(data['make'], 80)
    model = clean_text(data['model'], 120)
    powertrain = data['powertrain']
    year = int(data['year'])
    odometer = data['mileage']
    if not isinstance(odometer, str):
        raise ValueError
    mileage = float(odometer) if odometer.strip() else None
    sale_date = date.fromisoformat(data['date'])
    if (powertrain not in ('BEV', 'PHEV') or not 1990 <= year <= sale_date.year + 1
            or not 1990 <= sale_date.year <= 2100
            or (mileage is not None and (not math.isfinite(mileage) or not 0 <= mileage <= 1_000_000))):
        raise ValueError
    return [make, model, powertrain, str(year), str(mileage) if mileage is not None else '', sale_date.isoformat()]


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, body, content_type):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, status, data):
        self.send_bytes(status, json.dumps(data, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def local_host(self):
        port = self.server.server_port
        return self.headers.get('Host') in (f'127.0.0.1:{port}', f'localhost:{port}')

    def do_GET(self):
        if self.path == '/' and self.local_host():
            self.send_bytes(200, HTML.encode(), 'text/html; charset=utf-8')
        else:
            self.reply(404, {'error': 'Էջը չի գտնվել։'})

    def do_POST(self):
        if self.path != '/predict' or not self.local_host():
            self.reply(404, {'error': 'Էջը չի գտնվել։'})
            return
        port = self.server.server_port
        if self.headers.get('Origin') not in (None, f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
            self.reply(403, {'error': 'Հարցումը թույլատրված չէ։'})
            return
        if self.headers.get_content_type() != 'application/json':
            self.reply(415, {'error': 'Հարցման սխալ ձևաչափ։'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                raise ValueError
            self.connection.settimeout(8)
            args = vehicle_args(json.loads(self.rfile.read(length)))
        except (ValueError, TypeError, KeyError, TimeoutError, RecursionError):
            self.reply(400, {'error': 'Ստուգիր մեքենայի տվյալները, տարին, ամսաթիվը և վազքը։'})
            return
        try:
            result = subprocess.run([str(PYTHON), str(CLI), '--vehicle', *args],
                                    cwd=PROJECT, capture_output=True, text=True, timeout=45)
            match = PRICE.search(result.stdout) if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f'Prediction failed: {exc}', file=sys.stderr)
            match = None
        if match:
            self.reply(200, {'price': float(match.group(1).replace(',', ''))})
        else:
            if 'result' in locals() and result.stderr:
                print(result.stderr.rstrip(), file=sys.stderr)
            self.reply(422, {'error': 'Մոդելը չկարողացավ գնահատել գինը։ Ստուգիր տվյալները կամ նախագծի Python միջավայրը։'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if not CLI.is_file() or not MODEL.is_file():
        parser.exit(1, 'Put predict_web.py in MLproject, next to predict.py, with models/best_model.joblib present.\n')
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError as exc:
        parser.exit(1, f'Cannot launch the local page: {exc}. Try --port 8766.\n')
    with server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'{url}  (Ctrl+C to stop)', flush=True)
        if not args.no_browser:
            opener = Timer(.25, webbrowser.open, (url,))
            opener.daemon = True
            opener.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
