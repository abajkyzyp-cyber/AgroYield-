from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import sqlite3, json, csv, io, random, math, webbrowser, threading, os, sys
from urllib.parse import urlparse, parse_qs

ROOT=Path(__file__).resolve().parent
DB=ROOT/'agroyield.sqlite3'
CROPS=['Бидай','Арпа','Сұлы']
REGIONS=['Ақмола','Қостанай','Солтүстік Қазақстан','Қарағанды']
FEATURES=['rain','temp','soil','fert']
FIELDS=['year','region','crop','area','rain','temp','soil','fert','yield']

def connect():
    c=sqlite3.connect(DB,timeout=10); c.row_factory=sqlite3.Row; return c

def init():
    with connect() as c:
        c.executescript('''CREATE TABLE IF NOT EXISTS observations(id INTEGER PRIMARY KEY, year INTEGER, region TEXT, crop TEXT, area REAL, rain REAL, temp REAL, soil REAL, fert REAL, yield REAL, source TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS forecasts(id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, crop TEXT, rain REAL,temp REAL,soil REAL,fert REAL,area REAL,prediction REAL,mae REAL,train_n INTEGER,source TEXT);
CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY, title TEXT, sprint INTEGER, owner TEXT, status TEXT, points INTEGER);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);''')
        if not c.execute("SELECT 1 FROM settings WHERE key='seeded'").fetchone():
            rng=random.Random(1701); data=[]
            for year in range(2016,2026):
                for region in REGIONS:
                    for crop in CROPS:
                        for field in range(10):
                            rain=rng.uniform(145,420); temp=rng.uniform(15,25); soil=rng.uniform(30,85); fert=rng.uniform(10,95); area=rng.uniform(30,600)
                            y={'Бидай':0.8,'Арпа':1.05,'Сұлы':0.9}[crop]+.006*(rain-200)-.08*(temp-20)+.019*(soil-50)+.009*(fert-40)+rng.gauss(0,.16)
                            data.append((year,region,crop,round(area,1),round(rain,1),round(temp,1),round(soil,1),round(fert,1),round(max(.15,y),2),'Демо'))
            c.executemany('INSERT INTO observations(year,region,crop,area,rain,temp,soil,fert,yield,source) VALUES(?,?,?,?,?,?,?,?,?,?)',data)
            c.executemany('INSERT INTO tasks(title,sprint,owner,status,points) VALUES(?,?,?,?,?)',[
                ('Талаптарды жинау және WBS',1,'Product Owner','done',3),('Деректер моделін жобалау',1,'Developer','done',5),('CSV импорт және тексеру',1,'Developer','done',5),('Регрессия моделін әзірлеу',2,'Data Analyst','done',8),('Дашборд және графиктер',2,'Developer','done',5),('Тәуекелдерді бағалау',2,'Scrum Master','doing',3),('Нақты деректермен пилоттық сынақ',3,'Data Analyst','todo',8),('Қорғау және қорытынды есеп',3,'Product Owner','todo',3)])
            c.execute("INSERT INTO settings VALUES('seeded','1')")

def number(v,name,lo,hi):
    try: x=float(v)
    except (TypeError,ValueError): raise ValueError(name+': сан енгізіңіз')
    if not math.isfinite(x) or not lo<=x<=hi: raise ValueError(f'{name}: {lo}–{hi} аралығы қажет')
    return x

def validate(d):
    year=number(d.get('year'),'Жыл',1990,2100)
    if year!=int(year): raise ValueError('Жыл бүтін сан болуы керек')
    if d.get('crop') not in CROPS or d.get('region') not in REGIONS: raise ValueError('Дақыл немесе өңір қате')
    return (int(year),d['region'],d['crop'],number(d.get('area'),'Аудан',.1,100000),number(d.get('rain'),'Жауын-шашын',0,2000),number(d.get('temp'),'Температура',-20,60),number(d.get('soil'),'Топырақ индексі',0,100),number(d.get('fert'),'Тыңайтқыш',0,1000),number(d.get('yield'),'Өнімділік',0,30))

def allrows(c,source='Демо',crop=None):
    q='SELECT * FROM observations WHERE source=?'; args=[source]
    if crop: q+=' AND crop=?'; args.append(crop)
    return [dict(r) for r in c.execute(q+' ORDER BY year,id',args)]

def solve(a,b):
    n=len(b); m=[list(a[i])+[b[i]] for i in range(n)]
    for j in range(n):
        k=max(range(j,n),key=lambda k:abs(m[k][j])); m[j],m[k]=m[k],m[j]
        if abs(m[j][j])<1e-10: raise ValueError('Модельді есептеу мүмкін емес')
        v=m[j][j]; m[j]=[x/v for x in m[j]]
        for i in range(n):
            if i!=j:
                v=m[i][j]; m[i]=[x-v*y for x,y in zip(m[i],m[j])]
    return [r[-1] for r in m]

def fit(rows):
    n=len(rows); means=[sum(r[k] for r in rows)/n for k in FEATURES]; sd=[max(1e-8,math.sqrt(sum((r[k]-m)**2 for r in rows)/n)) for k,m in zip(FEATURES,means)]
    X=[[1]+[(r[k]-m)/s for k,m,s in zip(FEATURES,means,sd)] for r in rows]
    a=[[sum(x[i]*x[j] for x in X)+(0.01 if i==j and i else 0) for j in range(5)] for i in range(5)]
    b=[sum(x[i]*r['yield'] for x,r in zip(X,rows)) for i in range(5)]
    beta=solve(a,b)
    def predict(d): return max(0,sum(x*y for x,y in zip(beta,[1]+[(d[k]-m)/s for k,m,s in zip(FEATURES,means,sd)])))
    return predict,[beta[i+1]/sd[i] for i in range(4)]

def model(c,crop,source):
    rows=allrows(c,source,crop); years=sorted({r['year'] for r in rows})
    if len(rows)<25 or len(years)<2: raise ValueError('Кемінде 25 жазба және 2 бөлек жыл керек')
    cutoff=years[max(1,int(len(years)*.8))]; train=[r for r in rows if r['year']<cutoff]; test=[r for r in rows if r['year']>=cutoff]
    if len(train)<15 or len(test)<5: raise ValueError('Оқытуға 15, тексеруге 5 жазба қажет')
    pred,coef=fit(train); errors=[pred(r)-r['yield'] for r in test]; mae=sum(map(abs,errors))/len(errors); rmse=math.sqrt(sum(e*e for e in errors)/len(errors)); avg=sum(r['yield'] for r in test)/len(test); den=sum((r['yield']-avg)**2 for r in test)
    full,coefs=fit(rows)
    return full,dict(train_n=len(train),test_n=len(test),cutoff=cutoff,mae=round(mae,3),rmse=round(rmse,3),r2=round(1-sum(e*e for e in errors)/den,3) if den>0 else None,coefs=coefs,total=len(rows),ranges={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in FEATURES})

def dashboard(c,source):
    rows=allrows(c,source)
    def avg(rs): return round(sum(r['area']*r['yield'] for r in rs)/sum(r['area'] for r in rs),2) if rs else 0
    return dict(count=len(rows),avg=avg(rows),area=round(sum(r['area'] for r in rows),1),years=len(set(r['year'] for r in rows)),trend=[dict(label=str(y),value=avg([r for r in rows if r['year']==y])) for y in sorted({r['year'] for r in rows})],crops=[dict(label=x,value=avg([r for r in rows if r['crop']==x])) for x in CROPS],regions=[dict(label=x,value=avg([r for r in rows if r['region']==x])) for x in REGIONS])

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send(self,data,status=200,ctype='application/json; charset=utf-8'):
        if not isinstance(data,bytes): data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8')
        self.send_response(status); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
    def body(self):
        n=int(self.headers.get('Content-Length',0))
        if n>8_000_000: raise ValueError('Файл тым үлкен (8 MB)')
        return json.loads(self.rfile.read(n))
    def do_GET(self):
        u=urlparse(self.path); p=u.path; q=parse_qs(u.query); source=q.get('source',['Демо'])[0]
        try:
            if p=='/': return self.send((ROOT/'index.html').read_bytes(),ctype='text/html; charset=utf-8')
            if p in ['/style.css','/ui.js']: return self.send((ROOT/p[1:]).read_bytes(),ctype='text/css; charset=utf-8' if p.endswith('css') else 'text/javascript; charset=utf-8')
            with connect() as c:
                if p=='/api/dashboard': return self.send(dashboard(c,source))
                if p=='/api/records':
                    rows=allrows(c,source); crop=q.get('crop',[''])[0]; region=q.get('region',[''])[0]; year=q.get('year',[''])[0]
                    rows=[r for r in rows if (not crop or r['crop']==crop) and (not region or r['region']==region) and (not year or str(r['year'])==year)]; rows.reverse(); page=max(1,int(q.get('page',['1'])[0])); return self.send(dict(total=len(rows),rows=rows[(page-1)*20:page*20]))
                if p=='/api/export':
                    out=io.StringIO(); w=csv.writer(out); w.writerow(FIELDS); w.writerows([[r[k] for k in FIELDS] for r in allrows(c,source)]); self.send_response(200); self.send_header('Content-Type','text/csv; charset=utf-8'); self.send_header('Content-Disposition','attachment; filename=agroyield.csv'); self.end_headers(); self.wfile.write(out.getvalue().encode('utf-8-sig')); return
                if p=='/api/history': return self.send([dict(r) for r in c.execute('SELECT * FROM forecasts ORDER BY id DESC LIMIT 100')])
                if p=='/api/tasks': return self.send([dict(r) for r in c.execute('SELECT * FROM tasks ORDER BY sprint,id')])
            self.send({'error':'Табылмады'},404)
        except (ValueError,TypeError) as e: self.send({'error':str(e)},400)
    def do_POST(self):
        try:
            d=self.body(); p=urlparse(self.path).path
            with connect() as c:
                if p=='/api/record':
                    vals=validate(d); c.execute('INSERT INTO observations(year,region,crop,area,rain,temp,soil,fert,yield,source) VALUES(?,?,?,?,?,?,?,?,?,?)',vals+('Жеке',)); result={'ok':True}
                elif p=='/api/delete':
                    cur=c.execute("DELETE FROM observations WHERE id=? AND source='Жеке'",(int(d['id']),)); result={'ok':bool(cur.rowcount)}
                elif p=='/api/import':
                    reader=csv.DictReader(io.StringIO(d['csv'].lstrip('\ufeff'))); data=[]
                    if not reader.fieldnames or not set(FIELDS).issubset(reader.fieldnames): raise ValueError('CSV бағандары: '+', '.join(FIELDS))
                    for i,r in enumerate(reader,2):
                        if i>100001: raise ValueError('100 000 жолдан артық емес')
                        try: data.append(validate(r)+('Жеке',))
                        except ValueError as e: raise ValueError(f'{i}-жол: {e}')
                    if not data: raise ValueError('CSV бос')
                    c.executemany('INSERT INTO observations(year,region,crop,area,rain,temp,soil,fert,yield,source) VALUES(?,?,?,?,?,?,?,?,?,?)',data); result={'count':len(data)}
                elif p=='/api/predict':
                    crop=d.get('crop'); source=d.get('source','Демо')
                    if crop not in CROPS or source not in ['Демо','Жеке']: raise ValueError('Дақыл немесе дерек көзі қате')
                    v=dict(rain=number(d.get('rain'),'Жауын-шашын',0,2000),temp=number(d.get('temp'),'Температура',-20,60),soil=number(d.get('soil'),'Топырақ',0,100),fert=number(d.get('fert'),'Тыңайтқыш',0,1000)); area=number(d.get('area'),'Аудан',.1,100000)
                    f,m=model(c,crop,source); y=f(v); result=dict(m,prediction=round(y,3),production=round(y*area,2),low=round(max(0,y-m['mae']),3),high=round(y+m['mae'],3),warnings=[k for k in FEATURES if not m['ranges'][k][0]<=v[k]<=m['ranges'][k][1]])
                    if d.get('save'): c.execute('INSERT INTO forecasts(crop,rain,temp,soil,fert,area,prediction,mae,train_n,source) VALUES(?,?,?,?,?,?,?,?,?,?)',(crop,v['rain'],v['temp'],v['soil'],v['fert'],area,y,m['mae'],m['train_n'],source))
                elif p=='/api/task':
                    if d.get('status') not in ['todo','doing','done']: raise ValueError('Мәртебе қате')
                    c.execute('UPDATE tasks SET status=? WHERE id=?',(d['status'],int(d['id']))); result={'ok':True}
                else: return self.send({'error':'Табылмады'},404)
            self.send(result)
        except (ValueError,KeyError,TypeError,sqlite3.Error) as e: self.send({'error':str(e)},400)

def main():
    init(); port=int(os.environ.get('AGROYIELD_PORT','8081')); server=ThreadingHTTPServer(('127.0.0.1',port),Handler); url=f'http://127.0.0.1:{port}'; print('AgroYield Analytics: '+url,flush=True)
    if '--no-browser' not in sys.argv: threading.Timer(.6,lambda:webbrowser.open(url)).start()
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
if __name__=='__main__': main()
