"""
El Hareketiyle Bilgisayar Kumandası
===================================
Kameraya el işareti yaparak YouTube'u ve bilgisayarı kontrol et.

  Açık avuç (tut)          -> Oynat / Durdur
  Zafer işareti (V)        -> Sonraki video
  İşaret parmağı yukarı    -> Tam ekran aç / kapat
  Başparmak yukarı (tut)   -> Sesi aç
  Başparmak aşağı (tut)    -> Sesi kıs
  Yumruk (1 sn tut)        -> Ekran görüntüsü (masaüstüne kaydeder)
  Eli sağa savur           -> 10 saniye ileri
  Eli sola savur           -> 10 saniye geri
  Rock işareti (tut)       -> Kumandayı kilitle / aç (yanlışlıkla tetiklemeyi önler)

Kullanım:
  python el_kumandasi.py
  Program açılınca YouTube sekmesine bir kez tıkla, sonra el hareketlerini yap.
  Çıkmak için: kamera penceresine tıklayıp Q'ya bas ya da terminalde Ctrl+C.
"""

import subprocess
import sys
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0
MAC = sys.platform == "darwin"

# ---------------------------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------------------------
AYARLAR = {
    "kamera_no": 0,
    "guven": 0.6,              # hareketin kabul edilmesi için en düşük güven
    "ses_adimi": 6,            # her seferde ses ne kadar değişsin (0-100)
    "ses_tekrar_sn": 0.3,      # başparmak tutulurken ses ne sıklıkla değişsin
    "savurma_mesafe": 0.22,    # el, ekran genişliğinin bu kadarını hızla geçerse savurma sayılır
    "savurma_sure_sn": 0.35,
}

KLASOR = Path(__file__).resolve().parent
MODEL_YOLU = KLASOR / "modeller" / "gesture_recognizer.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
             "gesture_recognizer/float16/1/gesture_recognizer.task")

YESIL = (70, 210, 110)
KIRMIZI = (235, 80, 70)
SARI = (245, 195, 50)
BEYAZ = (245, 245, 245)
GRI = (160, 160, 160)
MAVI = (90, 170, 255)

EL_BAGLANTILARI = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


# ---------------------------------------------------------------------------
# Bilgisayarda yapılacak işler
# ---------------------------------------------------------------------------
def tus_bas(*tuslar):
    if len(tuslar) == 1:
        pyautogui.press(tuslar[0])
    else:
        pyautogui.hotkey(*tuslar)


def ses_seviyesi():
    if not MAC:
        return None
    try:
        cikti = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"],
                               capture_output=True, text=True, timeout=2).stdout.strip()
        return int(cikti)
    except Exception:
        return None


def ses_degistir(adim):
    if MAC:
        subprocess.run(["osascript", "-e",
                        f"set volume output volume ((output volume of (get volume settings)) + {adim})"],
                       capture_output=True)
    else:
        for _ in range(max(1, abs(adim) // 2)):
            pyautogui.press("volumeup" if adim > 0 else "volumedown")


def ekran_goruntusu():
    yol = Path.home() / "Desktop" / f"ekran_{datetime.now():%Y%m%d_%H%M%S}.png"
    if MAC:
        subprocess.run(["screencapture", "-x", str(yol)])
    else:
        pyautogui.screenshot(str(yol))
    return yol


# Her hareket: Türkçe adı, ne yaptığı, kaç saniye tutulmalı, tek sefer mi tekrarlı mı
HAREKETLER = {
    "Open_Palm":   {"ad": "Açık avuç",         "is": "Oynat / Durdur",  "tut": 0.5, "tekrar": False,
                    "eylem": lambda: tus_bas("k")},
    "Victory":     {"ad": "Zafer işareti",     "is": "Sonraki video",   "tut": 0.4, "tekrar": False,
                    "eylem": lambda: tus_bas("shift", "n")},
    "Pointing_Up": {"ad": "İşaret parmağı",    "is": "Tam ekran",       "tut": 0.5, "tekrar": False,
                    "eylem": lambda: tus_bas("f")},
    "Thumb_Up":    {"ad": "Başparmak yukarı",  "is": "Sesi aç",         "tut": 0.3, "tekrar": True,
                    "eylem": lambda: ses_degistir(+AYARLAR["ses_adimi"])},
    "Thumb_Down":  {"ad": "Başparmak aşağı",   "is": "Sesi kıs",        "tut": 0.3, "tekrar": True,
                    "eylem": lambda: ses_degistir(-AYARLAR["ses_adimi"])},
    "Closed_Fist": {"ad": "Yumruk",            "is": "Ekran görüntüsü", "tut": 1.0, "tekrar": False,
                    "eylem": ekran_goruntusu},
    "ILoveYou":    {"ad": "Rock işareti",      "is": "Kilitle / Aç",    "tut": 0.8, "tekrar": False,
                    "eylem": None},
}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def model_indir():
    MODEL_YOLU.parent.mkdir(exist_ok=True)
    if not MODEL_YOLU.exists():
        print("El hareketi modeli indiriliyor (sadece ilk çalıştırmada)...")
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


FONT = font_yukle(18)
FONT_KUCUK = font_yukle(15)
FONT_BUYUK = font_yukle(30)


# ---------------------------------------------------------------------------
# Kumanda mantığı
# ---------------------------------------------------------------------------
class Kumanda:
    def __init__(self):
        self.kilitli = False
        self.aktif = None          # şu an tutulan hareket
        self.baslangic = 0.0       # o hareket ne zamandan beri tutuluyor
        self.tetiklendi = False
        self.son_tekrar = 0.0
        self.son_savurma = -10.0
        self.bilek_gecmisi = deque()
        self.mesaj = ""
        self.mesaj_bitis = 0.0
        self.ses = ses_seviyesi()
        self.ilerleme = 0.0        # tutma çubuğu (0-1)

    def bildir(self, metin, simdi):
        self.mesaj = metin
        self.mesaj_bitis = simdi + 1.6
        print(f"[{datetime.now():%H:%M:%S}] {metin}")

    def calistir(self, kod, simdi):
        h = HAREKETLER[kod]
        if kod == "ILoveYou":
            self.kilitli = not self.kilitli
            self.bildir("Kumanda KİLİTLENDİ" if self.kilitli else "Kumanda AÇIK", simdi)
            return
        try:
            sonuc = h["eylem"]()
        except Exception as hata:
            self.bildir(f"Hata: {hata}", simdi)
            return
        if kod in ("Thumb_Up", "Thumb_Down"):
            self.ses = ses_seviyesi()
            metin = h["is"] + (f"  ({self.ses})" if self.ses is not None else "")
        elif kod == "Closed_Fist":
            metin = f"Ekran görüntüsü kaydedildi: {sonuc.name}"
        else:
            metin = h["is"]
        self.bildir(metin, simdi)

    def guncelle(self, kod, el, simdi):
        """kod: tanınan hareketin adı (yoksa None), el: el noktaları (yoksa None)"""
        hareketli = False

        # --- savurma (el hızla sağa/sola gidiyor mu?) ---
        if el is not None:
            self.bilek_gecmisi.append((simdi, el[0].x))
            while self.bilek_gecmisi and simdi - self.bilek_gecmisi[0][0] > AYARLAR["savurma_sure_sn"]:
                self.bilek_gecmisi.popleft()
            dx = el[0].x - self.bilek_gecmisi[0][1]
            hareketli = abs(dx) > 0.06
            if (not self.kilitli and abs(dx) > AYARLAR["savurma_mesafe"]
                    and simdi - self.son_savurma > 1.0 and kod not in ("Closed_Fist", "ILoveYou")):
                tus_bas("l" if dx > 0 else "j")
                self.bildir("10 saniye ileri  >>" if dx > 0 else "<<  10 saniye geri", simdi)
                self.son_savurma = simdi
                self.bilek_gecmisi.clear()
                self.tetiklendi = True   # savurma bitince avuç "oynat/durdur" sanılmasın
                return
        else:
            self.bilek_gecmisi.clear()

        # --- tutulan hareket ---
        if kod != self.aktif:
            self.aktif, self.baslangic, self.tetiklendi, self.son_tekrar = kod, simdi, False, 0.0
        if kod is None or kod not in HAREKETLER:
            self.ilerleme = 0.0
            return

        h = HAREKETLER[kod]
        if hareketli and not h["tekrar"]:
            self.baslangic = simdi  # el hareket halindeyken tek seferlik komut sayma
        tutuldu = simdi - self.baslangic
        self.ilerleme = min(1.0, tutuldu / h["tut"])

        if simdi - self.son_savurma < 0.8:
            return
        if self.kilitli and kod != "ILoveYou":
            return
        if h["tekrar"]:
            if tutuldu >= h["tut"] and simdi - self.son_tekrar >= AYARLAR["ses_tekrar_sn"]:
                self.calistir(kod, simdi)
                self.son_tekrar = simdi
        elif not self.tetiklendi and tutuldu >= h["tut"]:
            self.calistir(kod, simdi)
            self.tetiklendi = True

    # --- ekran -------------------------------------------------------------
    def ciz(self, kare, el, simdi):
        g, y = kare.shape[1], kare.shape[0]
        if el is not None:
            noktalar = [(int(n.x * g), int(n.y * y)) for n in el]
            renk = (110, 110, 110) if self.kilitli else (90, 220, 120)
            for a, b in EL_BAGLANTILARI:
                cv2.line(kare, noktalar[a], noktalar[b], renk, 2)
            for p in noktalar:
                cv2.circle(kare, p, 4, (255, 255, 255), -1)

        img = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")

        # sol üst: durum
        d.rounded_rectangle([10, 10, 290, 96], radius=10, fill=(0, 0, 0, 160))
        if self.kilitli:
            d.text((22, 18), "KİLİTLİ", font=FONT, fill=KIRMIZI)
        else:
            d.text((22, 18), "KUMANDA AÇIK", font=FONT, fill=YESIL)
        if self.aktif in HAREKETLER:
            h = HAREKETLER[self.aktif]
            d.text((22, 44), f"{h['ad']}: {h['is']}", font=FONT_KUCUK, fill=BEYAZ)
            d.rounded_rectangle([22, 70, 278, 82], radius=6, fill=(255, 255, 255, 50))
            if self.ilerleme > 0:
                d.rounded_rectangle([22, 70, 22 + int(256 * self.ilerleme), 82], radius=6, fill=MAVI)
        else:
            d.text((22, 44), "Elini kameraya göster", font=FONT_KUCUK, fill=GRI)

        # sağ: hareket listesi
        satirlar = [(v["ad"], v["is"]) for v in HAREKETLER.values()]
        satirlar += [("Sağa savur", "10 sn ileri"), ("Sola savur", "10 sn geri")]
        sx = g - 300
        d.rounded_rectangle([sx, 10, g - 10, 22 + 24 * len(satirlar)], radius=10, fill=(0, 0, 0, 150))
        for i, (ad, isi) in enumerate(satirlar):
            secili = self.aktif in HAREKETLER and HAREKETLER[self.aktif]["ad"] == ad
            d.text((sx + 12, 18 + i * 24), ad, font=FONT_KUCUK, fill=SARI if secili else BEYAZ)
            d.text((sx + 160, 18 + i * 24), isi, font=FONT_KUCUK, fill=SARI if secili else GRI)

        # alt: son yapılan iş
        if self.mesaj and simdi < self.mesaj_bitis:
            d.rounded_rectangle([20, y - 80, g - 20, y - 24], radius=14, fill=(30, 110, 230, 220))
            d.text((40, y - 72), self.mesaj, font=FONT_BUYUK, fill=BEYAZ)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------
def main():
    model = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_indir()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    ))

    kamera = cv2.VideoCapture(AYARLAR["kamera_no"])
    if not kamera.isOpened():
        print("Kamera açılamadı. AYARLAR içindeki 'kamera_no' değerini 1 yapmayı dene.")
        return
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    kumanda = Kumanda()
    pencere = "El Kumandasi"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(pencere, 640, 360)
    try:
        cv2.setWindowProperty(pencere, cv2.WND_PROP_TOPMOST, 1)  # hep üstte kalsın
    except Exception:
        pass

    print("Kumanda hazır. Şimdi YouTube sekmesine bir kez tıkla ve el hareketlerini yap.")
    print("Çıkmak için kamera penceresine tıklayıp Q'ya bas ya da burada Ctrl+C.")
    son_ts = 0
    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                print("Kameradan görüntü alınamıyor.")
                break
            kare = cv2.flip(kare, 1)  # ayna: sağa savurunca sağa gitsin
            simdi = time.monotonic()
            ts = max(int(simdi * 1000), son_ts + 1)
            son_ts = ts

            sonuc = model.recognize_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)), ts)

            kod, el = None, None
            if sonuc.hand_landmarks:
                el = sonuc.hand_landmarks[0]
            if sonuc.gestures and sonuc.gestures[0]:
                en_iyi = sonuc.gestures[0][0]
                if en_iyi.category_name != "None" and en_iyi.score >= AYARLAR["guven"]:
                    kod = en_iyi.category_name

            kumanda.guncelle(kod, el, simdi)
            cv2.imshow(pencere, kumanda.ciz(kare, el, simdi))

            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        kamera.release()
        cv2.destroyAllWindows()
        model.close()
        print("Kumanda kapatıldı.")


if __name__ == "__main__":
    main()
