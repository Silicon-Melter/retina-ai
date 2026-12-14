"""Minimal ONVIF media client (stdlib only). Credentials come from CAM_URL in roadside/.env; never printed.
    python3 onvif_cam.py show
    python3 onvif_cam.py set <encoder-config-token> <width> <height> <fps> <kbps> <gop>
"""
import base64, datetime, hashlib, os, re, sys, urllib.request
from pathlib import Path
from urllib.parse import unquote, urlparse

env = dict(l.split("=", 1) for l in (Path(__file__).resolve().parent.parent / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))
u = urlparse(env["CAM_URL"].strip().strip('"'))
USER, PASS, HOST = unquote(u.username), unquote(u.password), u.hostname
URL = f"http://{HOST}:2020/onvif/service"


def call(body):
    nonce = os.urandom(16)
    created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + PASS.encode()).digest()).decode()
    env_ = f"""<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:trt="http://www.onvif.org/ver10/media/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema">
<s:Header><Security xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"><UsernameToken>
<Username>{USER}</Username><Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</Password>
<Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">{base64.b64encode(nonce).decode()}</Nonce>
<Created xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd">{created}</Created></UsernameToken></Security></s:Header>
<s:Body>{body}</s:Body></s:Envelope>"""
    req = urllib.request.Request(URL, env_.encode(), {"Content-Type": "application/soap+xml; charset=utf-8"})
    try:
        return urllib.request.urlopen(req, timeout=10).read().decode()
    except urllib.error.HTTPError as e:
        return e.read().decode()


def strip(x):
    return re.sub(r"<(/?)[\w-]+:", r"<\1", x)


if sys.argv[1] == "show":
    r = strip(call("<trt:GetVideoEncoderConfigurations/>"))
    for c in re.findall(r"<Configurations token=\"([^\"]+)\">(.*?)</Configurations>", r, re.S):
        tok, x = c
        g = lambda t: (re.search(f"<{t}>([^<]*)</{t}>", x) or [None, "?"])[1]
        print(f"{tok}: {g('Name')} {g('Encoding')} {g('Width')}x{g('Height')} fps={g('FrameRateLimit')} "
              f"kbps={g('BitrateLimit')} gop={g('GovLength')} quality={g('Quality')} profile={g('H264Profile')}")
    if "Configurations" not in r:
        print(r[:1500])
    for tok in re.findall(r"<Configurations token=\"([^\"]+)\"", r):
        o = strip(call(f"<trt:GetVideoEncoderConfigurationOptions><trt:ConfigurationToken>{tok}</trt:ConfigurationToken></trt:GetVideoEncoderConfigurationOptions>"))
        h = re.search(r"<H264>(.*?)</H264>", o, re.S)
        h = h.group(1) if h else o[:600]
        res = re.findall(r"<Width>(\d+)</Width><Height>(\d+)</Height>", re.sub(r"\s", "", h))
        rng = lambda t: re.sub(r"\s", "", (re.search(f"<{t}>(.*?)</{t}>", h, re.S) or [None, "?"])[1])
        print(f"  options {tok}: res={res} fps={rng('FrameRateRange')} gov={rng('GovLengthRange')} "
              f"bitrate={re.sub(chr(10), '', (re.search(r'<BitrateRange>(.*?)</BitrateRange>', o, re.S) or [None, '?'])[1])}")
elif sys.argv[1] == "set":
    tok, w, h, fps, kbps, gop = sys.argv[2:8]
    r = strip(call(f"<trt:GetVideoEncoderConfiguration><trt:ConfigurationToken>{tok}</trt:ConfigurationToken></trt:GetVideoEncoderConfiguration>"))
    x = re.search(r"<Configuration token=.*?</Configuration>", r, re.S).group(0)
    for t, v in (("Width", w), ("Height", h), ("FrameRateLimit", fps), ("BitrateLimit", kbps), ("GovLength", gop)):
        x = re.sub(f"<{t}>[^<]*</{t}>", f"<{t}>{v}</{t}>", x)
    x = re.sub(r"<(/?)(?!/)([A-Za-z])", r"<\1tt:\2", x).replace("<tt:Configuration ", "<trt:Configuration ").replace("</tt:Configuration>", "</trt:Configuration>")
    r = call(f"<trt:SetVideoEncoderConfiguration>{x}<trt:ForcePersistence>true</trt:ForcePersistence></trt:SetVideoEncoderConfiguration>")
    print("OK" if "SetVideoEncoderConfigurationResponse" in r else strip(r)[:1500])
