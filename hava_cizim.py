"""
Havada Parmakla Çizim
=====================
Kameraya işaret parmağını göstererek havada çizim yap.

  Sadece işaret parmağı açık      -> ÇİZ
  İşaret + orta parmak açık (V)   -> KALEMİ KALDIR / üstteki menüden seç
                                     (parmağını bir düğmenin üstünde yarım saniye tut)
  Diğer durumlar (yumruk vb.)     -> kalem kalkar

Menü: renkler, silgi, kalınlık, şekil düzeltme, arka plan (kamera / beyaz tahta),
      geri al, temizle, kaydet (masaüstüne PNG)

Şekil düzeltme açıkken: daire, kare, dikdörtgen, üçgen, oval ve düz çizgi çizdiğinde
program şekli tanır, kusursuz hale getirir ve adını sesli söyler.

Klavye (pencere seçiliyken): Z geri al, C temizle, S kaydet, Q çık
"""

import math
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

MAC = sys.platform == "darwin"

# ---------------------------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------------------------
AYARLAR = {
    "kamera_no": 0,
    "genislik": 1280,
    "yukseklik": 720,
    "yumusatma": 0.45,    # 0-1 arası; büyüdükçe çizgi daha yumuşak ama biraz gecikmeli
    "secim_sn": 0.4,      # menü düğmesini seçmek için parmağı tutma süresi
    "ince": 6,
    "kalin": 16,
    "silgi": 55,
    "menu_yukseklik": 78,
}

KLASOR = Path(__file__).resolve().parent
MODEL_YOLU = KLASOR / "modeller" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

# Renkler BGR (OpenCV sırası)
RENKLER = [
    ("Kırmızı", (60, 60, 230)),
    ("Turuncu", (40, 150, 255)),
    ("Sarı", (40, 220, 250)),
    ("Yeşil", (90, 200, 70)),
    ("Mavi", (230, 140, 40)),
    ("Mor", (200, 80, 170)),
    ("Pembe", (180, 120, 255)),
    ("Siyah", (30, 30, 30)),
    ("Beyaz", (250, 250, 250)),
]

DUGMELER = [{"tur": "renk", "ad": ad, "renk": renk} for ad, renk in RENKLER] + [
    {"tur": "silgi", "ad": "Silgi"},
    {"tur": "kalinlik", "ad": "Kalınlık"},
    {"tur": "sekil", "ad": "Şekil"},
    {"tur": "arka", "ad": "Arka plan"},
    {"tur": "geri", "ad": "Geri al"},
    {"tur": "temizle", "ad": "Temizle"},
    {"tur": "kaydet", "ad": "Kaydet"},
]

EL_BAGLANTILARI = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def model_indir():
    MODEL_YOLU.parent.mkdir(exist_ok=True)
    if not MODEL_YOLU.exists():
        print("El modeli indiriliyor (sadece ilk çalıştırmada)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_YOLU)
    return str(MODEL_YOLU)


def font_yukle(boyut):
    for aday in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                 "C:/Windows/Fonts/arial.ttf", "arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(aday, boyut)
        except OSError:
            continue
    return ImageFont.load_default()


FONT = font_yukle(15)
FONT_BUYUK = font_yukle(40)


def soyle(metin):
    """Sesli söyle (programı bekletmeden)."""
    def _calis():
        try:
            if MAC:
                if subprocess.run(["say", "-v", "Yelda", metin], capture_output=True).returncode != 0:
                    subprocess.run(["say", metin])
            else:
                import pyttsx3
                motor = pyttsx3.init()
                motor.say(metin)
                motor.runAndWait()
        except Exception:
            pass
    threading.Thread(target=_calis, daemon=True).start()


def parmak_durumu(el):
    """Hangi parmaklar açık? (uç, orta eklemden yukarıdaysa açık sayılır)"""
    def acik(uc, eklem):
        return el[uc].y < el[eklem].y
    return {
        "isaret": acik(8, 6),
        "orta": acik(12, 10),
        "yuzuk": acik(16, 14),
        "serce": acik(20, 18),
    }


# ---------------------------------------------------------------------------
# Şekil tanıma
# ---------------------------------------------------------------------------
def sekil_tani(noktalar):
    """Elle çizilmiş bir çizgiyi inceler. Tanırsa kusursuz şeklini döndürür."""
    if len(noktalar) < 10:
        return None
    p = np.array(noktalar, dtype=np.float32)
    yol = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    if yol < 80:
        return None
    bas_son = float(np.linalg.norm(p[0] - p[-1]))

    # Düz çizgi: noktaların baş-son hattından en fazla sapması, uzunluğa göre küçükse
    if bas_son > 80:
        yon = (p[-1] - p[0]) / bas_son
        sapma = np.abs((p[:, 0] - p[0, 0]) * yon[1] - (p[:, 1] - p[0, 1]) * yon[0])
        if sapma.max() < 0.08 * bas_son + 6:
            return {"ad": "Düz çizgi", "tip": "cizgi", "pts": np.array([p[0], p[-1]])}

    x, y, w, h = cv2.boundingRect(p.astype(np.int32))
    if bas_son > 0.35 * math.hypot(w, h):
        return None  # şekil kapanmamış

    kontur = p.reshape(-1, 1, 2)
    zarf = cv2.convexHull(kontur)
    alan = cv2.contourArea(zarf)
    cevre = cv2.arcLength(zarf, True)
    if alan < 1500 or cevre == 0:
        return None

    daireselik = 4 * math.pi * alan / (cevre ** 2)            # daire = 1, kare = 0.79, üçgen = 0.6
    dikdortgen = cv2.minAreaRect(zarf)
    dikdortgen_dolu = alan / max(1.0, dikdortgen[1][0] * dikdortgen[1][1])   # kare = 1, daire = 0.79
    ucgen_alan, ucgen = cv2.minEnclosingTriangle(zarf)
    ucgen_dolu = alan / max(1.0, ucgen_alan)                    # üçgen = 1, daire = 0.6

    M = cv2.moments(zarf)
    merkez = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])

    if daireselik > 0.86:
        r = float(np.mean(np.linalg.norm(p - merkez, axis=1)))
        return {"ad": "Daire", "tip": "daire", "merkez": merkez, "r": r}
    if dikdortgen_dolu > 0.87:
        (cx, cy), (rw, rh), aci = dikdortgen
        if min(rw, rh) / max(rw, rh) > 0.8:
            kenar = (rw + rh) / 2
            rw = rh = kenar
            ad = "Kare"
        else:
            ad = "Dikdörtgen"
        kutu = cv2.boxPoints(((cx, cy), (rw, rh), aci))
        return {"ad": ad, "tip": "cokgen", "pts": kutu}
    if ucgen_dolu > 0.82:
        ucgen = ucgen.reshape(3, 2)
        olcek = math.sqrt(ucgen_dolu)  # çevreleyen üçgeni çizilen boyuta küçült
        ucgen = merkez + (ucgen - merkez) * olcek
        return {"ad": "Üçgen", "tip": "cokgen", "pts": ucgen}
    if daireselik > 0.7 and len(noktalar) >= 5:
        elips = cv2.fitEllipse(kontur)
        return {"ad": "Oval", "tip": "elips", "elips": elips}
    return None


def cizgi_ciz(tuval, cizgi):
    renk, kal = cizgi["renk"], cizgi["kalinlik"]
    s = cizgi.get("sekil")
    if s is None:
        pts = cizgi["pts"]
        if len(pts) == 1:
            cv2.circle(tuval, pts[0], kal // 2, renk, -1, cv2.LINE_8)
        for a, b in zip(pts, pts[1:]):
            cv2.line(tuval, a, b, renk, kal, cv2.LINE_8)
    elif s["tip"] == "daire":
        cv2.circle(tuval, tuple(int(v) for v in s["merkez"]), int(s["r"]), renk, kal, cv2.LINE_8)
    elif s["tip"] == "elips":
        cv2.ellipse(tuval, s["elips"], renk, kal, cv2.LINE_8)
    elif s["tip"] == "cizgi":
        a, b = s["pts"].astype(int)
        cv2.line(tuval, tuple(a), tuple(b), renk, kal, cv2.LINE_8)
    else:
        cv2.polylines(tuval, [s["pts"].astype(np.int32).reshape(-1, 1, 2)], True, renk, kal, cv2.LINE_8)


# ---------------------------------------------------------------------------
# Çizim uygulaması
# ---------------------------------------------------------------------------
class Cizim:
    def __init__(self, g, y):
        self.g, self.y = g, y
        self.cizgiler = []           # bitmiş çizgiler
        self.aktif = None            # şu an çizilen çizgi
        self.tuval = np.zeros((y, g, 3), np.uint8)
        self.renk_no = 0
        self.silgi = False
        self.kalin = False
        self.sekil_duzelt = True
        self.tahta = False           # True: beyaz tahta, False: kamera görüntüsü
        self.imlec = None            # yumuşatılmış parmak ucu
        self.mod = "yok"             # "ciz", "sec", "yok"
        self.cizmeme_sayaci = 0
        self.uzerinde, self.uzerinde_bas, self.son_secilen = None, 0.0, None
        self.mesaj, self.mesaj_bitis = "", 0.0
        dg = g / len(DUGMELER)
        self.dugme_kutulari = [(int(i * dg), 0, int((i + 1) * dg), AYARLAR["menu_yukseklik"])
                               for i in range(len(DUGMELER))]

    # --- yardımcılar -------------------------------------------------------
    @property
    def renk(self):
        return (0, 0, 0) if self.silgi else RENKLER[self.renk_no][1]

    @property
    def kalinlik(self):
        if self.silgi:
            return AYARLAR["silgi"]
        return AYARLAR["kalin"] if self.kalin else AYARLAR["ince"]

    def bildir(self, metin, sesli=False):
        self.mesaj, self.mesaj_bitis = metin, time.monotonic() + 1.6
        if sesli:
            soyle(metin)

    def tuvali_yenile(self):
        self.tuval[:] = 0
        for c in self.cizgiler:
            cizgi_ciz(self.tuval, c)

    # --- çizgi -------------------------------------------------------------
    def cizgiyi_bitir(self):
        if self.aktif is None:
            return
        c, self.aktif = self.aktif, None
        if self.sekil_duzelt and not self.silgi:
            sekil = sekil_tani(c["pts"])
            if sekil:
                c["sekil"] = sekil
                self.cizgiler.append(c)
                self.tuvali_yenile()
                self.bildir(sekil["ad"] + "!", sesli=True)
                return
        self.cizgiler.append(c)

    def ciz(self, nokta):
        if self.aktif is None:
            self.aktif = {"renk": self.renk, "kalinlik": self.kalinlik, "pts": [nokta], "sekil": None}
            cv2.circle(self.tuval, nokta, self.kalinlik // 2, self.renk, -1, cv2.LINE_8)
            return
        son = self.aktif["pts"][-1]
        if math.dist(son, nokta) > 160:   # el bir anda çok sıçradıysa yeni çizgi başlat
            self.cizgiyi_bitir()
            self.ciz(nokta)
            return
        if math.dist(son, nokta) >= 2:
            cv2.line(self.tuval, son, nokta, self.renk, self.kalinlik, cv2.LINE_8)
            self.aktif["pts"].append(nokta)

    # --- menü --------------------------------------------------------------
    def dugmeye_bas(self, i):
        d = DUGMELER[i]
        t = d["tur"]
        if t == "renk":
            self.renk_no, self.silgi = i, False
            self.bildir(d["ad"])
        elif t == "silgi":
            self.silgi = True
            self.bildir("Silgi")
        elif t == "kalinlik":
            self.kalin = not self.kalin
            self.bildir("Kalın kalem" if self.kalin else "İnce kalem")
        elif t == "sekil":
            self.sekil_duzelt = not self.sekil_duzelt
            self.bildir("Şekil düzeltme " + ("açık" if self.sekil_duzelt else "kapalı"))
        elif t == "arka":
            self.tahta = not self.tahta
            self.bildir("Beyaz tahta" if self.tahta else "Kamera")
        elif t == "geri":
            if self.cizgiler:
                self.cizgiler.pop()
                self.tuvali_yenile()
                self.bildir("Geri alındı")
        elif t == "temizle":
            self.cizgiler.clear()
            self.tuvali_yenile()
            self.bildir("Temizlendi")
        elif t == "kaydet":
            yol = self.kaydet()
            self.bildir(f"Kaydedildi: {yol.name}", sesli=False)
            soyle("Çizim kaydedildi")

    def kaydet(self):
        beyaz = np.full_like(self.tuval, 255)
        maske = self.tuval.any(axis=2)
        beyaz[maske] = self.tuval[maske]
        masaustu = Path.home() / "Desktop"
        yol = (masaustu if masaustu.exists() else KLASOR) / f"cizim_{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imwrite(str(yol), beyaz)
        return yol

    # --- her kare ----------------------------------------------------------
    def guncelle(self, el, simdi):
        if el is None:
            self.mod = "yok"
            self.imlec = None
            self.cizmeme_sayaci += 1
            if self.cizmeme_sayaci > 3:
                self.cizgiyi_bitir()
            self.uzerinde = None
            return

        hedef = np.array([el[8].x * self.g, el[8].y * self.y])
        a = AYARLAR["yumusatma"]
        self.imlec = hedef if self.imlec is None else self.imlec * a + hedef * (1 - a)
        nokta = (int(self.imlec[0]), int(self.imlec[1]))

        p = parmak_durumu(el)
        if p["isaret"] and not p["orta"] and not p["yuzuk"]:
            self.mod = "ciz"
        elif p["isaret"] and p["orta"] and not p["yuzuk"]:
            self.mod = "sec"
        else:
            self.mod = "yok"

        menude = nokta[1] < AYARLAR["menu_yukseklik"]

        # menü seçimi: parmak ucu bir düğmenin üstünde bekletilirse
        if menude and self.mod in ("sec", "ciz"):
            i = next((k for k, (x1, y1, x2, y2) in enumerate(self.dugme_kutulari) if x1 <= nokta[0] < x2), None)
            if i != self.uzerinde:
                self.uzerinde, self.uzerinde_bas = i, simdi
            elif i is not None and i != self.son_secilen and simdi - self.uzerinde_bas >= AYARLAR["secim_sn"]:
                self.dugmeye_bas(i)
                self.son_secilen = i
        else:
            self.uzerinde = None
            self.son_secilen = None

        if self.mod == "ciz" and not menude:
            self.cizmeme_sayaci = 0
            self.ciz(nokta)
        else:
            self.cizmeme_sayaci += 1
            if self.cizmeme_sayaci > 3:   # kısa takılmalarda çizgi kopmasın
                self.cizgiyi_bitir()

    # --- ekran -------------------------------------------------------------
    def goruntu(self, kare, el, simdi):
        if self.tahta:
            ekran = np.full_like(kare, 255)
        else:
            ekran = (kare * 0.8).astype(np.uint8)
        maske = self.tuval.any(axis=2)
        ekran[maske] = self.tuval[maske]

        # el iskeleti (soluk)
        if el is not None:
            noktalar = [(int(n.x * self.g), int(n.y * self.y)) for n in el]
            renk = (200, 200, 200) if not self.tahta else (190, 190, 190)
            for a, b in EL_BAGLANTILARI:
                cv2.line(ekran, noktalar[a], noktalar[b], renk, 1, cv2.LINE_AA)

        # imleç
        if self.imlec is not None:
            n = (int(self.imlec[0]), int(self.imlec[1]))
            if self.silgi:
                cv2.circle(ekran, n, AYARLAR["silgi"] // 2, (120, 120, 120), 2, cv2.LINE_AA)
            elif self.mod == "ciz":
                cv2.circle(ekran, n, max(4, self.kalinlik // 2), self.renk, -1, cv2.LINE_AA)
            else:
                cv2.circle(ekran, n, 12, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(ekran, n, 12, (60, 60, 60), 1, cv2.LINE_AA)

        img = Image.fromarray(cv2.cvtColor(ekran, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")
        self._menu_ciz(d, simdi)

        # alt bilgi
        mod_yazi = {"ciz": "ÇİZİYOR", "sec": "Kalem kalktı / menü", "yok": "Bekliyor"}[self.mod]
        arac = "Silgi" if self.silgi else RENKLER[self.renk_no][0]
        alt = f"{mod_yazi}   |   {arac}, {'kalın' if self.kalin else 'ince'}   |   Şekil düzeltme: {'açık' if self.sekil_duzelt else 'kapalı'}"
        d.rounded_rectangle([10, self.y - 40, self.g - 10, self.y - 8], radius=10, fill=(0, 0, 0, 140))
        d.text((24, self.y - 33), alt, font=FONT, fill=(240, 240, 240))
        d.text((self.g - 300, self.y - 33), "Z: geri al  C: temizle  S: kaydet  Q: çık",
               font=FONT, fill=(170, 170, 170))

        # bildirim
        if self.mesaj and simdi < self.mesaj_bitis:
            kutu = d.textbbox((0, 0), self.mesaj, font=FONT_BUYUK)
            gw = kutu[2] - kutu[0]
            x = (self.g - gw) // 2
            d.rounded_rectangle([x - 24, 100, x + gw + 24, 160], radius=16, fill=(30, 110, 230, 225))
            d.text((x, 106), self.mesaj, font=FONT_BUYUK, fill=(255, 255, 255))

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _menu_ciz(self, d, simdi):
        d.rectangle([0, 0, self.g, AYARLAR["menu_yukseklik"]], fill=(25, 25, 30, 215))
        for i, (dg, (x1, y1, x2, y2)) in enumerate(zip(DUGMELER, self.dugme_kutulari)):
            secili = ((dg["tur"] == "renk" and i == self.renk_no and not self.silgi)
                      or (dg["tur"] == "silgi" and self.silgi))
            if dg["tur"] == "renk":
                b, g_, r = dg["renk"]
                d.ellipse([(x1 + x2) // 2 - 17, 10, (x1 + x2) // 2 + 17, 44], fill=(r, g_, b),
                          outline=(255, 255, 255) if secili else (90, 90, 90), width=3 if secili else 1)
                etiket = dg["ad"]
            else:
                if dg["tur"] == "kalinlik":
                    etiket = "Kalın" if self.kalin else "İnce"
                elif dg["tur"] == "sekil":
                    etiket = "Şekil: " + ("açık" if self.sekil_duzelt else "kapalı")
                elif dg["tur"] == "arka":
                    etiket = "Tahta" if self.tahta else "Kamera"
                else:
                    etiket = dg["ad"]
                d.rounded_rectangle([x1 + 5, 8, x2 - 5, 46], radius=8,
                                    fill=(70, 110, 200) if secili else (55, 55, 62))
                kutu = d.textbbox((0, 0), dg["ad"], font=FONT)
                d.text(((x1 + x2 - (kutu[2] - kutu[0])) // 2, 18), dg["ad"], font=FONT, fill=(240, 240, 240))
                if dg["tur"] not in ("kalinlik", "sekil", "arka"):
                    etiket = ""
            if etiket:
                kutu = d.textbbox((0, 0), etiket, font=FONT)
                d.text(((x1 + x2 - (kutu[2] - kutu[0])) // 2, 52), etiket, font=FONT,
                       fill=(255, 255, 255) if secili else (170, 170, 170))
            # seçme ilerleme çubuğu
            if i == self.uzerinde and i != self.son_secilen:
                oran = min(1.0, (simdi - self.uzerinde_bas) / AYARLAR["secim_sn"])
                d.rectangle([x1 + 5, AYARLAR["menu_yukseklik"] - 5, x1 + 5 + int((x2 - x1 - 10) * oran),
                             AYARLAR["menu_yukseklik"]], fill=(90, 170, 255))


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------
def main():
    model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_indir()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ))

    kamera = cv2.VideoCapture(AYARLAR["kamera_no"])
    if not kamera.isOpened():
        print("Kamera açılamadı. AYARLAR içindeki 'kamera_no' değerini 1 yapmayı dene.")
        return
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, AYARLAR["genislik"])
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, AYARLAR["yukseklik"])
    ok, kare = kamera.read()
    if not ok:
        print("Kameradan görüntü alınamıyor.")
        return
    y, g = kare.shape[:2]

    cizim = Cizim(g, y)
    pencere = "Havada Cizim"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(pencere, g, y)
    print("Hazır! Sadece işaret parmağınla çiz, iki parmakla (V) kalemi kaldır ve menüden seç.")

    son_ts = 0
    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                break
            kare = cv2.flip(kare, 1)
            simdi = time.monotonic()
            ts = max(int(simdi * 1000), son_ts + 1)
            son_ts = ts
            sonuc = model.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)), ts)
            el = sonuc.hand_landmarks[0] if sonuc.hand_landmarks else None

            cizim.guncelle(el, simdi)
            cv2.imshow(pencere, cizim.goruntu(kare, el, simdi))

            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), ord("Q"), 27):
                break
            elif tus in (ord("z"), ord("Z")):
                cizim.dugmeye_bas(next(i for i, d in enumerate(DUGMELER) if d["tur"] == "geri"))
            elif tus in (ord("c"), ord("C")):
                cizim.dugmeye_bas(next(i for i, d in enumerate(DUGMELER) if d["tur"] == "temizle"))
            elif tus in (ord("s"), ord("S")):
                cizim.dugmeye_bas(next(i for i, d in enumerate(DUGMELER) if d["tur"] == "kaydet"))
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        kamera.release()
        cv2.destroyAllWindows()
        model.close()


if __name__ == "__main__":
    main()
