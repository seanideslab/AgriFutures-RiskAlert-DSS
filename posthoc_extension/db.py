import urllib.request,urllib.parse,json,sys
B='https://hist.databento.com/v0/'
def get(ep,**k):
    try: return json.load(urllib.request.urlopen(B+ep+'?'+urllib.parse.urlencode(k),timeout=60))
    except urllib.error.HTTPError as e: return e.read()[:300]
def res(**k):
    r=urllib.request.Request(B+'symbology.resolve',data=urllib.parse.urlencode(k).encode()); return json.load(urllib.request.urlopen(r,timeout=60))
def ts(**k):
    k.setdefault('encoding','csv'); k.update(pretty_px='true',pretty_ts='true',map_symbols='true')
    r=urllib.request.Request(B+'timeseries.get_range',data=urllib.parse.urlencode(k).encode()); return urllib.request.urlopen(r,timeout=300).read().decode()
