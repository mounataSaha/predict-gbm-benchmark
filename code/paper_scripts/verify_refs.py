import re, json, time, subprocess, unicodedata, difflib, sys, urllib.parse
s=open('references.bib').read()
ents=re.findall(r'@(\w+)\{([^,]+),(.*?)\n\}',s,flags=re.S)
def norm(x):
    x=re.sub(r'\\[`\'"^~=.]\{?\\?(\w)\}?',r'\1',x); x=re.sub(r'\\[a-zA-Z]+','',x)
    x=unicodedata.normalize('NFKD',x); x=''.join(c for c in x if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9 ]','',re.sub(r'[{}]','',x).lower()).strip()
def get(url):
    r=subprocess.run(['curl','-s','-m','25','-A','refcheck (mailto:mounatasaha2002@gmail.com)',url],capture_output=True,text=True)
    return r.stdout
out=[]
for t,k,b in ents:
    g=lambda f:(re.search(f+r'\s*=\s*\{(.*?)\},?\n',b+'\n',flags=re.S) or [None,None])[1]
    doi=g('doi'); ti=g('title'); yr=g('year'); au=g('author')
    fa=norm(au.split(' and ')[0].split(',')[0]) if au else ''
    res={'key':k,'doi':doi,'bib_year':yr}
    if not doi: res['status']='NO DOI'; out.append(res); continue
    j=get('https://api.crossref.org/works/'+urllib.parse.quote(doi))
    try:
        m=json.loads(j)['message']; src='crossref'
        ct=norm(' '.join(m.get('title',[''])))
        fam=norm((m.get('author') or [{}])[0].get('family',''))
        y=None
        for f in ('published-print','published','issued','published-online'):
            if m.get(f,{}).get('date-parts',[[None]])[0][0]: y=m[f]['date-parts'][0][0]; break
        rel=m.get('update-to') or []; ret=[u for u in (m.get('relation',{}).get('is-retracted-by') or [])]
        flags=[u.get('type') for u in rel]
    except Exception:
        j=get('https://api.datacite.org/dois/'+urllib.parse.quote(doi))
        try:
            m=json.loads(j)['data']['attributes']; src='datacite'
            ct=norm(m['titles'][0]['title']); fam=norm((m.get('creators') or [{}])[0].get('familyName','') or (m.get('creators') or [{}])[0].get('name',''))
            y=m.get('publicationYear'); flags=[]; ret=[]
        except Exception:
            res['status']='NOT FOUND'; out.append(res); continue
    sim=difflib.SequenceMatcher(None,norm(ti),ct).ratio()
    res.update({'src':src,'title_sim':round(sim,2),'first_author_match':(fa[:5]==fam[:5]) if fam else None,'rec_year':y,'bib_first':fa,'rec_first':fam,'flags':flags,'retracted_by':bool(ret)})
    res['status']='OK' if sim>0.85 and (fa[:5]==fam[:5] or not fam) and str(y)==str(yr) else 'CHECK'
    out.append(res); time.sleep(0.2)
json.dump(out,open('refcheck.json','w'),indent=1)
for r in out: print(r['status'],r['key'],{k:v for k,v in r.items() if k not in('key','status','doi')} if r['status']!='OK' else r.get('title_sim'))
