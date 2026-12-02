"""
Kafa Oyunları
=============
Klavyesiz, faresiz: sadece yüzünle oynanan iki oyun.

  1) Ağız Kuşu   : Ağzını aç-kapa, kuş kanat çırpsın. Boruların arasından geç.
  2) Kafa Yarışı : Kafanı sağa sola eğerek arabayı sür. Arabalardan kaç, altın topla.

Menüde oyunu seçmek için kafanı o tarafa eğip bekle.
Oyun bitince: ağzını aç = tekrar oyna, kafanı eğip bekle = menüye dön.

Klavye (pencere seçiliyken):
  1 / 2  : oyun seç      Boşluk : ağız açma yerine
  M      : menü          K      : yeniden ayarla (düz bak)
  Q      : çık
"""

import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

MAC = sys.platform == "darwin"
W, H = 960, 600

AYARLAR = {
    "kamera_no": 0,
    "agiz_acik_esik": 0.38,   # ağız bu değerin üstündeyse açık sayılır (0-1)
    "agiz_kapali_esik": 0.22,
    "egim_max": 18,           # kafayı kaç derece eğince araba yolun kenarına gitsin
    "secim_egim": 14,         # menüde seçim için gereken eğim (derece)
    "secim_sn": 1.0,
}

KLASOR = Path(__file__).resolve().parent
MODEL_YOLU = KLASOR / "modeller" / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
REKOR_DOSYASI = KLASOR / "rekorlar.json"


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def model_indir():
    MODEL_YOLU.parent.mkdir(exist_ok=True)
    if not MODEL_YOLU.exists():
        print("Yüz modeli indiriliyor (sadece ilk çalıştırmada)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_YOLU)
    return str(MODEL_YOLU)


def ses(ad):
    """macOS sistem seslerinden birini çal (Pop, Tink, Basso, Hero...)."""
    if MAC:
        yol = f"/System/Library/Sounds/{ad}.aiff"
        if os.path.exists(yol):
            subprocess.Popen(["afplay", yol], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def rekorlari_yukle():
    try:
        return json.loads(REKOR_DOSYASI.read_text(encoding="utf-8"))
    except Exception:
        return {"kus": 0, "yaris": 0}


REKORLAR = rekorlari_yukle()


def rekor_kontrol(oyun, skor):
    """Yeni rekorsa kaydeder ve True döndürür."""
    if skor > REKORLAR.get(oyun, 0):
        REKORLAR[oyun] = skor
        try:
            REKOR_DOSYASI.write_text(json.dumps(REKORLAR), encoding="utf-8")
        except Exception:
            pass
        return True
    return False


_FONTLAR = {}


def font(boyut):
    if boyut not in _FONTLAR:
        for aday in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                     "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                     "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
            try:
                _FONTLAR[boyut] = ImageFont.truetype(aday, boyut)
                break
            except OSError:
                continue
        else:
            _FONTLAR[boyut] = ImageFont.load_default()
    return _FONTLAR[boyut]


class Yazilar:
    """Türkçe karakterli yazıları en sonda tek seferde basmak için biriktirir."""

    def __init__(self):
        self.liste = []

    def ekle(self, metin, x, y, boyut=26, renk=(255, 255, 255), orta=False, golge=True):
        self.liste.append((metin, x, y, boyut, renk, orta, golge))

    def bas(self, img):
        if not self.liste:
            return img
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for metin, x, y, boyut, renk, orta, golge in self.liste:
            f = font(boyut)
            if orta:
                kutu = d.textbbox((0, 0), metin, font=f)
                x = x - (kutu[2] - kutu[0]) // 2
            if golge:
                d.text((x + 2, y + 2), metin, font=f, fill=(0, 0, 0))
            d.text((x, y), metin, font=f, fill=renk)
        self.liste = []
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def dikey_gecis(ust, alt):
    """Gökyüzü gibi yukarıdan aşağı renk geçişli arka plan (BGR)."""
    t = np.linspace(0, 1, H)[:, None, None]
    img = (np.array(ust) * (1 - t) + np.array(alt) * t).astype(np.uint8)
    return np.repeat(img, W, axis=1)


# ---------------------------------------------------------------------------
# Yüz takibi
# ---------------------------------------------------------------------------
class Yuz:
    def __init__(self):
        self.var = False
        self.ham_egim = 0.0
        self.egim = 0.0            # derece; + sağa, - sola (senin açından)
        self.notr = None           # düz bakarkenki eğim
        self.kal_ornekler = []
        self.agiz = 0.0
        self.agiz_acik = False
        self.agiz_acildi = False   # bu karede yeni açıldıysa True
        self.son_gorulme = 0.0

    def ayarla(self):
        self.notr = None
        self.kal_ornekler = []

    def guncelle(self, sonuc, g, y, simdi):
        self.agiz_acildi = False
        if not sonuc.face_landmarks:
            self.var = False
            return
        self.var = True
        self.son_gorulme = simdi
        n = sonuc.face_landmarks[0]
        a, b = sorted([n[33], n[263]], key=lambda p: p.x)   # iki gözün dış köşesi
        self.ham_egim = math.degrees(math.atan2((b.y - a.y) * y, (b.x - a.x) * g))

        if self.notr is None:
            self.kal_ornekler.append(self.ham_egim)
            if len(self.kal_ornekler) >= 20:
                self.notr = float(np.median(self.kal_ornekler))
        self.egim = self.ham_egim - (self.notr or 0.0)

        if sonuc.face_blendshapes:
            skor = {k.category_name: k.score for k in sonuc.face_blendshapes[0]}
            self.agiz = skor.get("jawOpen", 0.0)
        if not self.agiz_acik and self.agiz > AYARLAR["agiz_acik_esik"]:
            self.agiz_acik = True
            self.agiz_acildi = True
        elif self.agiz_acik and self.agiz < AYARLAR["agiz_kapali_esik"]:
            self.agiz_acik = False


class EgimSecici:
    """Kafayı bir tarafa eğip bekleyince seçim yapar (-1 sol, +1 sağ)."""

    def __init__(self):
        self.yon, self.bas = 0, 0.0

    def guncelle(self, yuz, simdi):
        yon = 0
        if yuz.var and yuz.notr is not None:
            if yuz.egim < -AYARLAR["secim_egim"]:
                yon = -1
            elif yuz.egim > AYARLAR["secim_egim"]:
                yon = 1
        if yon != self.yon:
            self.yon, self.bas = yon, simdi
        if yon and simdi - self.bas >= AYARLAR["secim_sn"]:
            self.yon, self.bas = 0, simdi + 0.8   # hemen tekrar seçmesin
            return yon
        return 0

    def ilerleme(self, simdi):
        return 0.0 if not self.yon else max(0.0, min(1.0, (simdi - self.bas) / AYARLAR["secim_sn"]))


# ---------------------------------------------------------------------------
# Oyun 1: Ağız Kuşu
# ---------------------------------------------------------------------------
class KusOyunu:
    kod = "kus"
    ZEMIN = H - 70
    KUS_X = 230
    R = 20
    BORU_G = 86
    YERCEKIMI = 1500
    ZIPLA = -470

    def __init__(self):
        self.arka = dikey_gecis((235, 200, 120), (250, 235, 200))
        self.bulutlar = [(random.randint(0, W), random.randint(40, 260), random.randint(40, 80)) for _ in range(6)]
        self.sifirla()

    def sifirla(self):
        self.durum = "hazir"
        self.y, self.vy = H / 2, 0.0
        self.borular = []
        self.skor = 0
        self.zaman = 0.0
        self.sonraki_boru = 1.0
        self.hiz = 230
        self.bitis = 0.0
        self.yeni_rekor = False
        self.kanat = 0.0

    def bitir(self, simdi):
        self.durum, self.bitis = "bitti", simdi
        ses("Basso")
        self.yeni_rekor = rekor_kontrol(self.kod, self.skor)
        if self.yeni_rekor:
            ses("Hero")

    def guncelle(self, dt, yuz, simdi):
        self.zaman += dt
        self.kanat = max(0.0, self.kanat - dt)
        if self.durum == "hazir":
            self.y = H / 2 + 12 * math.sin(self.zaman * 4)
            if yuz.agiz_acildi:
                self.durum, self.vy, self.kanat = "oyun", self.ZIPLA, 0.15
            return
        if self.durum == "bitti":
            self.vy += self.YERCEKIMI * dt
            self.y = min(self.y + self.vy * dt, self.ZEMIN - self.R)
            if yuz.agiz_acildi and simdi - self.bitis > 1.0:
                self.sifirla()
            return

        if yuz.agiz_acildi:
            self.vy, self.kanat = self.ZIPLA, 0.15
        self.vy += self.YERCEKIMI * dt
        self.y += self.vy * dt
        self.hiz = 230 + self.skor * 4

        self.sonraki_boru -= dt
        if self.sonraki_boru <= 0:
            bosluk = max(160, 215 - self.skor * 2)
            ust = random.randint(70, self.ZEMIN - 70 - bosluk)
            self.borular.append({"x": float(W + 40), "ust": ust, "bosluk": bosluk, "gecti": False})
            self.sonraki_boru = 1.6
        for b in self.borular:
            b["x"] -= self.hiz * dt
            if not b["gecti"] and b["x"] + self.BORU_G < self.KUS_X - self.R:
                b["gecti"] = True
                self.skor += 1
                ses("Pop")
        self.borular = [b for b in self.borular if b["x"] > -self.BORU_G - 20]

        r = self.R - 4  # biraz affedici çarpışma
        if self.y - r < 0 or self.y + r > self.ZEMIN:
            self.bitir(simdi)
            return
        for b in self.borular:
            if self.KUS_X + r > b["x"] and self.KUS_X - r < b["x"] + self.BORU_G:
                if self.y - r < b["ust"] or self.y + r > b["ust"] + b["bosluk"]:
                    self.bitir(simdi)
                    return

    def ciz(self, yazi, simdi):
        img = self.arka.copy()
        for x0, yb, r in self.bulutlar:
            x = int((x0 - self.zaman * 25) % (W + 200) - 100)
            for dx, dy, k in ((0, 0, 1.0), (r * 0.8, 8, 0.8), (-r * 0.8, 10, 0.7)):
                cv2.ellipse(img, (int(x + dx), int(yb + dy)), (int(r * k), int(r * k * 0.6)), 0, 0, 360,
                            (255, 255, 255), -1, cv2.LINE_AA)
        for b in self.borular:
            x = int(b["x"])
            alt_y = b["ust"] + b["bosluk"]
            for y1, y2, kapak_y in ((0, b["ust"], b["ust"] - 28), (alt_y, self.ZEMIN, alt_y)):
                cv2.rectangle(img, (x, y1), (x + self.BORU_G, y2), (70, 185, 90), -1)
                cv2.rectangle(img, (x + 10, y1), (x + 22, y2), (120, 225, 140), -1)
                cv2.rectangle(img, (x, y1), (x + self.BORU_G, y2), (40, 110, 50), 2)
                cv2.rectangle(img, (x - 8, kapak_y), (x + self.BORU_G + 8, kapak_y + 28), (70, 185, 90), -1)
                cv2.rectangle(img, (x - 8, kapak_y), (x + self.BORU_G + 8, kapak_y + 28), (40, 110, 50), 2)
        # zemin
        cv2.rectangle(img, (0, self.ZEMIN), (W, H), (90, 170, 215), -1)
        cv2.rectangle(img, (0, self.ZEMIN), (W, self.ZEMIN + 14), (80, 190, 110), -1)
        kayma = int((self.zaman * self.hiz) % 40) if self.durum == "oyun" else 0
        for x in range(-kayma, W, 40):
            cv2.line(img, (x, self.ZEMIN + 14), (x + 20, H), (75, 150, 195), 6)
        # kuş
        cx, cy = self.KUS_X, int(self.y)
        cv2.circle(img, (cx, cy), self.R, (40, 205, 250), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), self.R, (30, 120, 170), 2, cv2.LINE_AA)
        kanat_y = cy - 8 if self.kanat > 0 else cy + 6
        cv2.ellipse(img, (cx - 8, kanat_y), (13, 7), -20 if self.kanat > 0 else 15, 0, 360,
                    (60, 230, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 8, cy - 6), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 10, cy - 6), 3, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([[cx + 16, cy], [cx + 32, cy + 4], [cx + 16, cy + 9]])], (40, 120, 245),
                     cv2.LINE_AA)

        yazi.ekle(str(self.skor), W // 2, 30, 64, orta=True)
        if self.durum == "hazir":
            yazi.ekle("Ağzını aç: kanat çırp!", W // 2, H // 2 + 60, 34, orta=True)
            yazi.ekle("Ağzını açıp kapadıkça kuş yükselir", W // 2, H // 2 + 104, 20, (230, 230, 230), orta=True)
        elif self.durum == "bitti":
            oyun_bitti_ekrani(img, yazi, self.skor, REKORLAR.get(self.kod, 0), self.yeni_rekor, simdi - self.bitis)
        return img


# ---------------------------------------------------------------------------
# Oyun 2: Kafa Yarışı
# ---------------------------------------------------------------------------
class YarisOyunu:
    kod = "yaris"
    YOL_YARI = 230
    ARABA_G, ARABA_Y = 58, 100
    ARABA_KONUM = H - 150
    ARABA_RENKLERI = [(220, 120, 40), (60, 170, 70), (170, 70, 170), (40, 160, 230), (200, 200, 200)]

    def __init__(self):
        self.sifirla()

    def sifirla(self):
        self.durum = "hazir"
        self.x = W / 2
        self.engeller, self.altinlar = [], []
        self.mesafe = 0.0
        self.altin = 0
        self.hiz = 280.0
        self.sonraki_engel = 1.5
        self.sonraki_altin = 0.6
        self.zaman = 0.0
        self.bitis = 0.0
        self.yeni_rekor = False
        self.kayma = 0.0

    @property
    def skor(self):
        return int(self.mesafe / 100) + self.altin * 5

    def bitir(self, simdi):
        self.durum, self.bitis = "bitti", simdi
        ses("Basso")
        self.yeni_rekor = rekor_kontrol(self.kod, self.skor)
        if self.yeni_rekor:
            ses("Hero")

    def guncelle(self, dt, yuz, simdi):
        self.zaman += dt
        sinir = self.YOL_YARI - self.ARABA_G / 2 - 12
        if self.durum != "bitti":
            oran = max(-1.0, min(1.0, yuz.egim / AYARLAR["egim_max"]))
            if abs(yuz.egim) < 2.5:   # küçük titremeler arabayı oynatmasın
                oran = 0.0
            hedef = W / 2 + oran * sinir
            self.x += (hedef - self.x) * min(1.0, dt * 9)

        if self.durum == "hazir":
            if yuz.agiz_acildi:
                self.durum = "oyun"
            return
        if self.durum == "bitti":
            if yuz.agiz_acildi and simdi - self.bitis > 1.0:
                self.sifirla()
            return

        self.hiz = min(720.0, 280 + self.mesafe * 0.018)
        self.mesafe += self.hiz * dt
        self.kayma = (self.kayma + self.hiz * dt) % 80

        sol = W / 2 - self.YOL_YARI + self.ARABA_G / 2 + 12
        sag = W / 2 + self.YOL_YARI - self.ARABA_G / 2 - 12
        self.sonraki_engel -= dt
        if self.sonraki_engel <= 0:
            self.engeller.append({"x": random.uniform(sol, sag), "y": -self.ARABA_Y,
                                  "renk": random.choice(self.ARABA_RENKLERI)})
            self.sonraki_engel = max(0.5, 1.35 - self.mesafe / 25000) * random.uniform(0.8, 1.2)
        self.sonraki_altin -= dt
        if self.sonraki_altin <= 0:
            self.altinlar.append({"x": random.uniform(sol, sag), "y": -20.0})
            self.sonraki_altin = random.uniform(0.9, 1.6)

        for e in self.engeller:
            e["y"] += self.hiz * 0.6 * dt   # diğer arabalar da ileri gidiyor, daha yavaş yaklaşır
        for a in self.altinlar:
            a["y"] += self.hiz * dt
        self.engeller = [e for e in self.engeller if e["y"] < H + 120]

        # çarpışma
        ax1, ax2 = self.x - self.ARABA_G / 2 + 6, self.x + self.ARABA_G / 2 - 6
        ay1, ay2 = self.ARABA_KONUM + 8, self.ARABA_KONUM + self.ARABA_Y - 8
        for e in self.engeller:
            if (ax1 < e["x"] + self.ARABA_G / 2 - 6 and ax2 > e["x"] - self.ARABA_G / 2 + 6
                    and ay1 < e["y"] + self.ARABA_Y - 8 and ay2 > e["y"] + 8):
                self.bitir(simdi)
                return
        kalan = []
        for a in self.altinlar:
            if abs(a["x"] - self.x) < 44 and ay1 - 20 < a["y"] < ay2 + 20:
                self.altin += 1
                ses("Tink")
            elif a["y"] < H + 30:
                kalan.append(a)
        self.altinlar = kalan

    def _araba(self, img, x, y, renk, oyuncu=False):
        x1, y1 = int(x - self.ARABA_G / 2), int(y)
        x2, y2 = x1 + self.ARABA_G, y1 + self.ARABA_Y
        for tx in (x1 - 5, x2 - 3):           # tekerlekler
            for ty in (y1 + 14, y2 - 32):
                cv2.rectangle(img, (tx, ty), (tx + 8, ty + 20), (25, 25, 25), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), renk, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 30), 2)
        cam = (60, 50, 40)
        on_cam = (y1 + 18, y1 + 36) if oyuncu else (y2 - 36, y2 - 18)
        arka_cam = (y2 - 28, y2 - 16) if oyuncu else (y1 + 16, y1 + 28)
        cv2.rectangle(img, (x1 + 8, on_cam[0]), (x2 - 8, on_cam[1]), cam, -1)
        cv2.rectangle(img, (x1 + 10, arka_cam[0]), (x2 - 10, arka_cam[1]), cam, -1)
        if oyuncu:
            cv2.rectangle(img, (int(x) - 4, y1), (int(x) + 4, y2), (255, 255, 255), -1)

    def ciz(self, yazi, simdi):
        img = np.full((H, W, 3), (70, 160, 80), np.uint8)
        yol_sol, yol_sag = int(W / 2 - self.YOL_YARI), int(W / 2 + self.YOL_YARI)
        k = int(self.kayma)
        for y in range(-80 + k, H, 80):       # çimen şeritleri
            cv2.rectangle(img, (0, y), (yol_sol, y + 40), (60, 145, 70), -1)
            cv2.rectangle(img, (yol_sag, y), (W, y + 40), (60, 145, 70), -1)
        cv2.rectangle(img, (yol_sol, 0), (yol_sag, H), (75, 75, 80), -1)
        for y in range(-80 + k, H, 80):       # kırmızı-beyaz kenar
            cv2.rectangle(img, (yol_sol - 12, y), (yol_sol, y + 40), (40, 40, 220), -1)
            cv2.rectangle(img, (yol_sol - 12, y + 40), (yol_sol, y + 80), (240, 240, 240), -1)
            cv2.rectangle(img, (yol_sag, y), (yol_sag + 12, y + 40), (40, 40, 220), -1)
            cv2.rectangle(img, (yol_sag, y + 40), (yol_sag + 12, y + 80), (240, 240, 240), -1)
        for serit in (1, 2):                  # şerit çizgileri
            sx = yol_sol + serit * (yol_sag - yol_sol) // 3
            for y in range(-80 + k, H, 80):
                cv2.rectangle(img, (sx - 3, y), (sx + 3, y + 40), (230, 230, 230), -1)

        for a in self.altinlar:
            c = (int(a["x"]), int(a["y"]))
            cv2.circle(img, c, 16, (30, 200, 250), -1, cv2.LINE_AA)
            cv2.circle(img, c, 16, (20, 140, 200), 2, cv2.LINE_AA)
            cv2.circle(img, c, 8, (80, 230, 255), 2, cv2.LINE_AA)
        for e in self.engeller:
            self._araba(img, e["x"], e["y"], e["renk"])
        self._araba(img, self.x, self.ARABA_KONUM, (50, 50, 220), oyuncu=True)

        yazi.ekle(f"Skor: {self.skor}", 20, 16, 30)
        yazi.ekle(f"Altın: {self.altin}", 20, 54, 22, (120, 230, 255))
        yazi.ekle(f"Hız: {int(self.hiz / 4)} km/s", 20, 84, 22, (230, 230, 230))
        if self.durum == "hazir":
            yazi.ekle("Kafanı sağa sola eğerek sür", W // 2, H // 2 - 60, 32, orta=True)
            yazi.ekle("Başlamak için ağzını aç", W // 2, H // 2 - 16, 26, (255, 230, 120), orta=True)
        elif self.durum == "bitti":
            oyun_bitti_ekrani(img, yazi, self.skor, REKORLAR.get(self.kod, 0), self.yeni_rekor, simdi - self.bitis)
        return img


def oyun_bitti_ekrani(img, yazi, skor, rekor, yeni_rekor, gecen):
    kaplama = img.copy()
    cv2.rectangle(kaplama, (W // 2 - 260, H // 2 - 130), (W // 2 + 260, H // 2 + 130), (40, 30, 30), -1)
    cv2.addWeighted(kaplama, 0.8, img, 0.2, 0, img)
    yazi.ekle("Oyun bitti!", W // 2, H // 2 - 115, 44, (255, 120, 120), orta=True)
    yazi.ekle(f"Skor: {skor}     Rekor: {rekor}", W // 2, H // 2 - 50, 30, orta=True)
    if yeni_rekor:
        yazi.ekle("YENİ REKOR!", W // 2, H // 2 - 8, 30, (120, 230, 255), orta=True)
    if gecen > 1.0:
        yazi.ekle("Tekrar oynamak için ağzını aç", W // 2, H // 2 + 46, 24, orta=True)
        yazi.ekle("Menü için kafanı eğip bekle", W // 2, H // 2 + 82, 20, (200, 200, 200), orta=True)


# ---------------------------------------------------------------------------
# Menü ve ekran parçaları
# ---------------------------------------------------------------------------
MENU_ARKA = dikey_gecis((90, 40, 50), (150, 70, 40))


def menu_ciz(yazi, yuz, secici, simdi):
    img = MENU_ARKA.copy()
    yazi.ekle("KAFA OYUNLARI", W // 2, 40, 54, (255, 230, 120), orta=True)
    yazi.ekle("Klavye yok, fare yok. Sadece yüzün.", W // 2, 108, 22, (220, 220, 220), orta=True)
    kartlar = [(-1, "Ağız Kuşu", "Ağzını açıp kapa,", "kuş kanat çırpsın", "kus", "< Kafanı SOLA eğ"),
               (1, "Kafa Yarışı", "Kafanı sağa sola eğ,", "arabayı sür", "yaris", "Kafanı SAĞA eğ >")]
    for yon, ad, s1, s2, kod, ipucu in kartlar:
        cx = W // 2 + yon * 210
        x1, y1, x2, y2 = cx - 180, 160, cx + 180, 470
        aktif = secici.yon == yon
        kaplama = img.copy()
        cv2.rectangle(kaplama, (x1, y1), (x2, y2), (60, 40, 40) if not aktif else (110, 70, 40), -1)
        cv2.addWeighted(kaplama, 0.75, img, 0.25, 0, img)
        cv2.rectangle(img, (x1, y1), (x2, y2), (120, 230, 255) if aktif else (140, 120, 120), 3)
        # küçük simge
        if kod == "kus":
            cv2.circle(img, (cx, 245), 32, (40, 205, 250), -1, cv2.LINE_AA)
            cv2.circle(img, (cx + 12, 235), 10, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (cx + 15, 235), 4, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.fillPoly(img, [np.array([[cx + 26, 245], [cx + 50, 252], [cx + 26, 260]])], (40, 120, 245), cv2.LINE_AA)
        else:
            cv2.rectangle(img, (cx - 28, 205), (cx + 28, 290), (50, 50, 220), -1)
            cv2.rectangle(img, (cx - 20, 222), (cx + 20, 240), (60, 50, 40), -1)
            cv2.rectangle(img, (cx - 4, 205), (cx + 4, 290), (255, 255, 255), -1)
        yazi.ekle(ad, cx, 300, 34, orta=True)
        yazi.ekle(s1, cx, 348, 20, (220, 220, 220), orta=True)
        yazi.ekle(s2, cx, 374, 20, (220, 220, 220), orta=True)
        yazi.ekle(f"Rekor: {REKORLAR.get(kod, 0)}", cx, 410, 20, (120, 230, 255), orta=True)
        yazi.ekle(ipucu, cx, 485, 22, (255, 230, 120) if aktif else (200, 200, 200), orta=True)
        if aktif:
            oran = secici.ilerleme(simdi)
            cv2.rectangle(img, (x1, y2 - 10), (x1 + int((x2 - x1) * oran), y2), (120, 230, 255), -1)

    if not yuz.var:
        yazi.ekle("Yüzünü göremiyorum, kameraya bak", W // 2, H - 60, 24, (255, 140, 140), orta=True)
    elif yuz.notr is None:
        yazi.ekle("Ayarlanıyor... kameraya düz bak", W // 2, H - 60, 24, (255, 230, 120), orta=True)
    else:
        yazi.ekle("Seçmek için kafanı o tarafa eğ ve 1 saniye bekle  (ya da 1 / 2 tuşu)",
                  W // 2, H - 60, 20, (220, 220, 220), orta=True)
    return img


def kamera_kosesi(img, kare, yuz, yazi):
    """Sağ üst köşede küçük kamera görüntüsü; altında eğim ve ağız göstergesi."""
    kw, kh = 160, 120
    x1, y1 = W - kw - 12, 12
    img[y1:y1 + kh, x1:x1 + kw] = cv2.resize(kare, (kw, kh))
    # göstergeler görüntünün alt kısmında, yarı saydam şerit üzerinde
    serit = img[y1 + kh - 34:y1 + kh, x1:x1 + kw]
    serit[:] = (serit * 0.35).astype(np.uint8)
    gy, ay = y1 + kh - 28, y1 + kh - 12
    bx1, bx2 = x1 + 44, x1 + kw - 8
    bw = bx2 - bx1
    # eğim
    cv2.rectangle(img, (bx1, gy), (bx2, gy + 7), (80, 80, 80), -1)
    oran = max(-1.0, min(1.0, yuz.egim / AYARLAR["egim_max"])) if yuz.var else 0.0
    cv2.line(img, (bx1 + bw // 2, gy - 2), (bx1 + bw // 2, gy + 9), (220, 220, 220), 1)
    cv2.circle(img, (int(bx1 + bw / 2 + oran * bw / 2), gy + 3), 6, (120, 230, 255), -1, cv2.LINE_AA)
    # ağız
    cv2.rectangle(img, (bx1, ay), (bx2, ay + 7), (80, 80, 80), -1)
    cv2.rectangle(img, (bx1, ay), (bx1 + int(bw * min(1.0, yuz.agiz)), ay + 7),
                  (90, 220, 120) if yuz.agiz_acik else (170, 170, 170), -1)
    esik_x = bx1 + int(bw * AYARLAR["agiz_acik_esik"])
    cv2.line(img, (esik_x, ay - 2), (esik_x, ay + 9), (255, 255, 255), 1)
    cv2.rectangle(img, (x1 - 2, y1 - 2), (x1 + kw + 1, y1 + kh + 1), (255, 255, 255), 2)
    yazi.ekle("Eğim", x1 + 6, gy - 4, 12, (230, 230, 230), golge=False)
    yazi.ekle("Ağız", x1 + 6, ay - 4, 12, (230, 230, 230), golge=False)


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------
def main():
    model = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_indir()),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    ))
    kamera = cv2.VideoCapture(AYARLAR["kamera_no"])
    if not kamera.isOpened():
        print("Kamera açılamadı. AYARLAR içindeki 'kamera_no' değerini 1 yapmayı dene.")
        return
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    yuz = Yuz()
    secici = EgimSecici()
    oyunlar = {"kus": KusOyunu(), "yaris": YarisOyunu()}
    ekran = "menu"
    yazi = Yazilar()
    pencere = "Kafa Oyunlari"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(pencere, W, H)
    print("Kafa Oyunları açıldı. Kameraya düz bak, sonra kafanı eğerek oyun seç.")

    onceki = time.monotonic()
    son_ts = 0
    bosluk = False
    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                print("Kameradan görüntü alınamıyor.")
                break
            kare = cv2.flip(kare, 1)
            simdi = time.monotonic()
            dt = min(0.05, simdi - onceki)
            onceki = simdi
            ts = max(int(simdi * 1000), son_ts + 1)
            son_ts = ts
            sonuc = model.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)), ts)
            yuz.guncelle(sonuc, kare.shape[1], kare.shape[0], simdi)
            if bosluk:
                yuz.agiz_acildi, bosluk = True, False

            if ekran == "menu":
                secim = secici.guncelle(yuz, simdi)
                if secim:
                    ekran = "kus" if secim < 0 else "yaris"
                    oyunlar[ekran].sifirla()
                img = menu_ciz(yazi, yuz, secici, simdi)
            else:
                oyun = oyunlar[ekran]
                if oyun.durum == "oyun" and not yuz.var:
                    img = oyun.ciz(yazi, simdi)          # yüz yoksa oyun duraklar
                    yazi.ekle("Duraklatıldı: kameraya bak", W // 2, H // 2, 34, (255, 230, 120), orta=True)
                else:
                    oyun.guncelle(dt, yuz, simdi)
                    img = oyun.ciz(yazi, simdi)
                if oyun.durum == "bitti" and simdi - oyun.bitis > 1.0 and secici.guncelle(yuz, simdi):
                    ekran = "menu"

            kamera_kosesi(img, kare, yuz, yazi)
            img = yazi.bas(img)
            cv2.imshow(pencere, img)

            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), ord("Q"), 27):
                break
            elif tus == ord("1"):
                ekran = "kus"
                oyunlar["kus"].sifirla()
            elif tus == ord("2"):
                ekran = "yaris"
                oyunlar["yaris"].sifirla()
            elif tus in (ord("m"), ord("M")):
                ekran = "menu"
            elif tus in (ord("k"), ord("K")):
                yuz.ayarla()
            elif tus == ord(" "):
                bosluk = True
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
