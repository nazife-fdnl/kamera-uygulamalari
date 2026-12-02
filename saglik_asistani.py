"""
Masa Başı Sağlık Asistanı
=========================
Laptop kamerasıyla seni izler ve şu durumlarda uyarır:
  - Kambur oturduğunda (baş-omuz duruşu)
  - Ekrana fazla yaklaştığında
  - Göz kırpma sıklığın düştüğünde (göz kuruluğu)
  - Her 20 dakikada bir: 20-20-20 göz molası
  - Uzun süre kalkmadan oturduğunda

Kullanım:
  python saglik_asistani.py

Tuşlar (kamera penceresi seçiliyken):
  K : yeniden kalibre et (dik otur, normal mesafede ekrana bak)
  S : sesli uyarıları aç / kapat
  Q : çık ve günlük raporu göster
"""

import csv
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# AYARLAR — kendine göre değiştirebilirsin
# ---------------------------------------------------------------------------
AYARLAR = {
    "kamera_no": 0,               # birden fazla kamera varsa 1, 2 dene
    "kalibrasyon_sn": 5,          # başta kaç saniye ölçüm alınsın
    "kambur_esik": 0.85,          # duruş oranı, kalibrasyonun %85'inin altına düşerse kambur
    "kambur_sure_sn": 10,         # kaç saniye kambur kalırsan uyarsın
    "yakin_esik": 1.25,           # yüzün kalibrasyondan %25 büyük görünürse çok yakınsın
    "yakin_sure_sn": 8,
    "min_kirpma_dk": 10,          # dakikada bundan az göz kırpıyorsan uyar
    "goz_mola_dk": 20,            # 20-20-20 kuralı
    "oturma_mola_dk": 50,         # bu kadar dakika kalkmazsan uyar
    "mola_sayilma_dk": 3,         # ekrandan bu kadar uzak kalırsan mola verdin sayılır
    "uyari_tekrar_sn": 90,        # aynı uyarıyı en erken kaç saniye sonra tekrarla
    "ses": True,
}

KLASOR = Path(__file__).resolve().parent
MODEL_KLASORU = KLASOR / "modeller"
GUNLUK_DOSYASI = KLASOR / "saglik_gunlugu.csv"

MODELLER = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}

YESIL = (60, 200, 90)
KIRMIZI = (235, 70, 60)
SARI = (240, 190, 40)
BEYAZ = (245, 245, 245)
GRI = (170, 170, 170)


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def model_indir(ad):
    MODEL_KLASORU.mkdir(exist_ok=True)
    yol = MODEL_KLASORU / ad
    if not yol.exists():
        print(f"{ad} indiriliyor (sadece ilk çalıştırmada)...")
        urllib.request.urlretrieve(MODELLER[ad], yol)
    return str(yol)


def font_yukle(boyut):
    adaylar = [
        "arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ]
    for aday in adaylar:
        try:
            return ImageFont.truetype(aday, boyut)
        except OSError:
            continue
    return ImageFont.load_default()


FONT = font_yukle(20)
FONT_BUYUK = font_yukle(28)


class Konusmaci:
    """Uyarıları sesli okur; programı dondurmamak için ayrı bir iş parçacığında çalışır."""

    def __init__(self):
        self.kuyruk = queue.Queue()
        threading.Thread(target=self._calis, daemon=True).start()

    def soyle(self, metin):
        if self.kuyruk.qsize() < 2:  # sesler birikmesin
            self.kuyruk.put(metin)

    def _calis(self):
        while True:
            metin = self.kuyruk.get()
            try:
                self._seslendir(metin)
            except Exception as hata:  # ses yoksa program yine çalışsın
                print(f"(Ses çalınamadı: {hata})")

    @staticmethod
    def _seslendir(metin):
        if sys.platform == "darwin":
            # macOS: Türkçe ses "Yelda"; yoksa varsayılan ses
            if subprocess.run(["say", "-v", "Yelda", metin], capture_output=True).returncode != 0:
                subprocess.run(["say", metin])
            return
        if sys.platform.startswith("linux") and (shutil.which("espeak-ng") or shutil.which("espeak")):
            komut = shutil.which("espeak-ng") or shutil.which("espeak")
            subprocess.run([komut, "-v", "tr", metin], capture_output=True)
            return
        try:  # Windows
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass
        import pyttsx3
        motor = pyttsx3.init()
        for ses in motor.getProperty("voices"):
            bilgi = f"{ses.id} {ses.name}".lower()
            if "turk" in bilgi or "tr-tr" in bilgi or "tr_tr" in bilgi:
                motor.setProperty("voice", ses.id)
                break
        motor.say(metin)
        motor.runAndWait()
        motor.stop()


def masaustu_bildirimi(mesaj):
    try:
        from plyer import notification
        notification.notify(title="Sağlık Asistanı", message=mesaj,
                            app_name="Sağlık Asistanı", timeout=6)
    except Exception:
        pass  # bildirim desteklenmiyorsa sessizce geç


# ---------------------------------------------------------------------------
# Ölçümler
# ---------------------------------------------------------------------------
def durus_orani(poz_noktalari):
    """Burun ile omuz hizası arasındaki dikey mesafe / omuz genişliği.
    Kamburlaşınca baş öne-aşağı düşer ve bu oran küçülür.
    Ekrana yaklaşıp uzaklaşmak oranı değiştirmez (ikisi birlikte büyür)."""
    burun, sol_omuz, sag_omuz = poz_noktalari[0], poz_noktalari[11], poz_noktalari[12]
    if min(sol_omuz.visibility, sag_omuz.visibility) < 0.5:
        return None
    genislik = abs(sol_omuz.x - sag_omuz.x)
    if genislik < 0.05:
        return None
    omuz_y = (sol_omuz.y + sag_omuz.y) / 2
    return (omuz_y - burun.y) / genislik


def yuz_genisligi(yuz_noktalari):
    """Yanaktan yanağa yüz genişliği (görüntü genişliğine oranla). Yaklaştıkça büyür."""
    return abs(yuz_noktalari[454].x - yuz_noktalari[234].x)


def goz_kapalilik(blendshapes):
    skorlar = {k.category_name: k.score for k in blendshapes}
    return (skorlar.get("eyeBlinkLeft", 0) + skorlar.get("eyeBlinkRight", 0)) / 2


# ---------------------------------------------------------------------------
# Asistan
# ---------------------------------------------------------------------------
class SaglikAsistani:
    def __init__(self):
        self.konusmaci = Konusmaci()
        self.ses_acik = AYARLAR["ses"]
        self.oran_gecmisi = deque(maxlen=15)
        self.genislik_gecmisi = deque(maxlen=15)
        self.kirpmalar = deque()
        self.goz_kapali = False
        self.son_uyarilar = {}
        self.aktif_mesaj = None
        self.mesaj_bitis = 0
        self.ist = {
            "baslangic": datetime.now(),
            "ekran_basinda_sn": 0.0,
            "kambur_sn": 0.0,
            "yakin_sn": 0.0,
            "kirpma": 0,
            "mola": 0,
            "uyarilar": {"kambur": 0, "yakin": 0, "kirpma": 0, "goz": 0, "oturma": 0},
        }
        self.oturma_sn = 0.0
        self.goz_sayac_sn = 0.0
        self.son_gorulme = time.monotonic()
        self.kambur_suresi = 0.0
        self.yakin_suresi = 0.0
        self.durum = {}
        self.kalibrasyonu_baslat()

    # --- kalibrasyon -------------------------------------------------------
    def kalibrasyonu_baslat(self):
        self.kalibre_ediliyor = True
        self.kalibrasyon_bitis = None
        self.kal_oranlar, self.kal_genislikler = [], []
        self.taban_oran = None
        self.taban_genislik = None

    def _kalibrasyon_adimi(self, oran, genislik, simdi):
        if self.kalibrasyon_bitis is None:
            self.kalibrasyon_bitis = simdi + AYARLAR["kalibrasyon_sn"]
            if self.ses_acik:
                self.konusmaci.soyle("Dik otur ve ekrana normal mesafede bak. Ayarlıyorum.")
        if oran is not None:
            self.kal_oranlar.append(oran)
        self.kal_genislikler.append(genislik)
        if simdi >= self.kalibrasyon_bitis and len(self.kal_genislikler) >= 20:
            self.taban_genislik = float(np.median(self.kal_genislikler))
            if len(self.kal_oranlar) >= 20:
                self.taban_oran = float(np.median(self.kal_oranlar))
            self.kalibre_ediliyor = False
            self.uyar("bilgi", "Ayar tamam. Seni izliyorum.", tekrar_sn=0, say=False)

    # --- uyarı -------------------------------------------------------------
    def uyar(self, tur, mesaj, tekrar_sn=None, say=True):
        simdi = time.monotonic()
        tekrar_sn = AYARLAR["uyari_tekrar_sn"] if tekrar_sn is None else tekrar_sn
        if simdi - self.son_uyarilar.get(tur, -1e9) < tekrar_sn:
            return
        self.son_uyarilar[tur] = simdi
        self.aktif_mesaj = mesaj
        self.mesaj_bitis = simdi + 6
        if tur in self.ist["uyarilar"]:
            self.ist["uyarilar"][tur] += 1
        print(f"[{datetime.now():%H:%M}] {mesaj}")
        if say:
            masaustu_bildirimi(mesaj)
            if self.ses_acik:
                self.konusmaci.soyle(mesaj)

    # --- her karede çağrılır ----------------------------------------------
    def guncelle(self, yuz_sonuc, poz_sonuc, simdi, dt):
        yuz_var = bool(yuz_sonuc.face_landmarks)
        self.durum = {"yuz_var": yuz_var}

        if not yuz_var:
            uzakta_sn = simdi - self.son_gorulme
            if uzakta_sn > 20:
                self.goz_sayac_sn = 0  # 20 sn'den uzun ekrandan uzaklaşmak göz molası sayılır
            if uzakta_sn > AYARLAR["mola_sayilma_dk"] * 60 and self.oturma_sn > 0:
                self.oturma_sn = 0
                self.ist["mola"] += 1
            self.kambur_suresi = self.yakin_suresi = 0
            return

        self.son_gorulme = simdi
        self.ist["ekran_basinda_sn"] += dt
        self.oturma_sn += dt
        self.goz_sayac_sn += dt

        yuz = yuz_sonuc.face_landmarks[0]
        genislik = yuz_genisligi(yuz)
        oran = durus_orani(poz_sonuc.pose_landmarks[0]) if poz_sonuc.pose_landmarks else None

        # göz kırpma
        if yuz_sonuc.face_blendshapes:
            kapalilik = goz_kapalilik(yuz_sonuc.face_blendshapes[0])
            if kapalilik > 0.5 and not self.goz_kapali:
                self.goz_kapali = True
                self.kirpmalar.append(simdi)
                self.ist["kirpma"] += 1
            elif kapalilik < 0.3:
                self.goz_kapali = False
        while self.kirpmalar and simdi - self.kirpmalar[0] > 60:
            self.kirpmalar.popleft()

        if self.kalibre_ediliyor:
            self._kalibrasyon_adimi(oran, genislik, simdi)
            return

        # duruş
        if oran is not None:
            self.oran_gecmisi.append(oran)
        kambur = False
        if self.taban_oran and self.oran_gecmisi:
            kambur = np.median(self.oran_gecmisi) < self.taban_oran * AYARLAR["kambur_esik"]
        self.kambur_suresi = self.kambur_suresi + dt if kambur else 0
        if kambur:
            self.ist["kambur_sn"] += dt
        if self.kambur_suresi >= AYARLAR["kambur_sure_sn"]:
            self.uyar("kambur", "Kamburlaştın. Sırtını dikleştir, omuzlarını geri al.")

        # mesafe
        self.genislik_gecmisi.append(genislik)
        yakin = np.median(self.genislik_gecmisi) > self.taban_genislik * AYARLAR["yakin_esik"]
        self.yakin_suresi = self.yakin_suresi + dt if yakin else 0
        if yakin:
            self.ist["yakin_sn"] += dt
        if self.yakin_suresi >= AYARLAR["yakin_sure_sn"]:
            self.uyar("yakin", "Ekrana çok yaklaştın. Biraz geri çekil.")

        # göz kırpma sıklığı (en az 1 dakikalık veri olunca)
        kirpma_dk = len(self.kirpmalar)
        if self.oturma_sn > 60 and kirpma_dk < AYARLAR["min_kirpma_dk"]:
            self.uyar("kirpma", "Az göz kırpıyorsun. Birkaç kez yavaşça göz kırp.", tekrar_sn=180)

        # 20-20-20 göz molası
        if self.goz_sayac_sn >= AYARLAR["goz_mola_dk"] * 60:
            self.uyar("goz", "Göz molası: 20 saniye boyunca 6 metre uzağa bak.", tekrar_sn=0)
            self.goz_sayac_sn = 0

        # uzun oturma
        if self.oturma_sn >= AYARLAR["oturma_mola_dk"] * 60:
            dk = int(self.oturma_sn // 60)
            self.uyar("oturma", f"{dk} dakikadır oturuyorsun. Kalk, biraz yürü ve esne.", tekrar_sn=600)

        self.durum.update(kambur=kambur, yakin=yakin, oran_var=oran is not None, kirpma_dk=kirpma_dk)

    # --- ekran -------------------------------------------------------------
    def ciz(self, kare):
        img = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")
        g, y = img.size
        d.rectangle([0, 0, 330, 205], fill=(0, 0, 0, 150))

        satirlar = []
        if not self.durum.get("yuz_var"):
            satirlar.append(("Seni göremiyorum", GRI))
        elif self.kalibre_ediliyor:
            kalan = max(0, (self.kalibrasyon_bitis or time.monotonic()) - time.monotonic())
            satirlar.append((f"Ayarlanıyor... {kalan:0.0f} sn", SARI))
            satirlar.append(("Dik otur, normal mesafede bak", BEYAZ))
        else:
            if self.taban_oran is None:
                satirlar.append(("Duruş: omuzlar görünmüyor", GRI))
            elif not self.durum.get("oran_var"):
                satirlar.append(("Duruş: omuzlar görünmüyor", GRI))
            elif self.durum.get("kambur"):
                satirlar.append(("Duruş: Kambur", KIRMIZI))
            else:
                satirlar.append(("Duruş: İyi", YESIL))
            satirlar.append(("Mesafe: Çok yakın", KIRMIZI) if self.durum.get("yakin") else ("Mesafe: İyi", YESIL))
            if self.oturma_sn > 60:
                kd = self.durum.get("kirpma_dk", 0)
                renk = KIRMIZI if kd < AYARLAR["min_kirpma_dk"] else YESIL
                satirlar.append((f"Göz kırpma: {kd}/dk", renk))
            else:
                satirlar.append(("Göz kırpma: ölçülüyor", GRI))

        satirlar.append((f"Oturma süresi: {int(self.oturma_sn // 60)} dk", BEYAZ))
        kalan_goz = max(0, AYARLAR["goz_mola_dk"] * 60 - self.goz_sayac_sn)
        satirlar.append((f"Göz molasına: {int(kalan_goz // 60)} dk", BEYAZ))
        satirlar.append((f"Ses: {'Açık' if self.ses_acik else 'Kapalı'}", GRI))

        for i, (metin, renk) in enumerate(satirlar):
            d.text((12, 10 + i * 30), metin, font=FONT, fill=renk)

        if self.aktif_mesaj and time.monotonic() < self.mesaj_bitis:
            d.rectangle([0, y - 110, g, y - 50], fill=(200, 40, 40, 210))
            d.text((16, y - 98), self.aktif_mesaj, font=FONT_BUYUK, fill=BEYAZ)

        d.rectangle([0, y - 36, g, y], fill=(0, 0, 0, 150))
        d.text((12, y - 30), "K: yeniden ayarla   S: ses aç/kapat   Q: çık", font=FONT, fill=GRI)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # --- rapor -------------------------------------------------------------
    def rapor(self):
        ist = self.ist
        toplam_dk = ist["ekran_basinda_sn"] / 60
        kambur_yuzde = 100 * ist["kambur_sn"] / ist["ekran_basinda_sn"] if ist["ekran_basinda_sn"] else 0
        yakin_yuzde = 100 * ist["yakin_sn"] / ist["ekran_basinda_sn"] if ist["ekran_basinda_sn"] else 0
        ort_kirpma = ist["kirpma"] / toplam_dk if toplam_dk >= 1 else 0
        u = ist["uyarilar"]

        print("\n========== GÜNLÜK RAPOR ==========")
        print(f"Ekran başında geçen süre : {toplam_dk:.0f} dakika")
        print(f"Kambur oturma            : {ist['kambur_sn'] / 60:.0f} dk (%{kambur_yuzde:.0f})")
        print(f"Ekrana çok yakın         : {ist['yakin_sn'] / 60:.0f} dk (%{yakin_yuzde:.0f})")
        print(f"Ortalama göz kırpma      : {ort_kirpma:.1f} / dakika (sağlıklı: 15-20)")
        print(f"Verilen mola sayısı      : {ist['mola']}")
        print(f"Uyarılar                 : kambur {u['kambur']}, yakınlık {u['yakin']}, "
              f"göz kırpma {u['kirpma']}, göz molası {u['goz']}, kalk {u['oturma']}")
        print("==================================")

        yeni = not GUNLUK_DOSYASI.exists()
        with open(GUNLUK_DOSYASI, "a", newline="", encoding="utf-8-sig") as f:
            yazar = csv.writer(f, delimiter=";")
            if yeni:
                yazar.writerow(["Tarih", "Başlangıç", "Ekran başında (dk)", "Kambur (%)", "Çok yakın (%)",
                                "Göz kırpma (/dk)", "Mola", "Kambur uyarısı", "Yakınlık uyarısı",
                                "Göz kırpma uyarısı", "Göz molası", "Kalk uyarısı"])
            yazar.writerow([ist["baslangic"].strftime("%Y-%m-%d"), ist["baslangic"].strftime("%H:%M"),
                            f"{toplam_dk:.0f}", f"{kambur_yuzde:.0f}", f"{yakin_yuzde:.0f}",
                            f"{ort_kirpma:.1f}", ist["mola"], u["kambur"], u["yakin"],
                            u["kirpma"], u["goz"], u["oturma"]])
        print(f"Rapor kaydedildi: {GUNLUK_DOSYASI}")


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------
def main():
    yuz_model = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_indir("face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    ))
    poz_model = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_indir("pose_landmarker_lite.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    ))

    kamera = cv2.VideoCapture(AYARLAR["kamera_no"])
    if not kamera.isOpened():
        print("Kamera açılamadı. AYARLAR içindeki 'kamera_no' değerini değiştirmeyi dene.")
        return
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    asistan = SaglikAsistani()
    onceki = time.monotonic()
    son_ts = 0
    pencere = "Masa Basi Saglik Asistani"
    print("Asistan başladı. Çıkmak için kamera penceresindeyken Q'ya bas.")

    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                print("Kameradan görüntü alınamıyor.")
                break
            kare = cv2.flip(kare, 1)  # ayna görüntüsü
            simdi = time.monotonic()
            dt = min(simdi - onceki, 1.0)
            onceki = simdi

            ts = max(int(simdi * 1000), son_ts + 1)  # zaman damgası hep artmalı
            son_ts = ts
            mp_kare = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
            yuz_sonuc = yuz_model.detect_for_video(mp_kare, ts)
            poz_sonuc = poz_model.detect_for_video(mp_kare, ts)

            asistan.guncelle(yuz_sonuc, poz_sonuc, simdi, dt)
            cv2.imshow(pencere, asistan.ciz(kare))

            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), ord("Q"), 27):
                break
            if tus in (ord("k"), ord("K")):
                asistan.kalibrasyonu_baslat()
            if tus in (ord("s"), ord("S")):
                asistan.ses_acik = not asistan.ses_acik
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break  # pencere kapatıldıysa
    except KeyboardInterrupt:
        pass
    finally:
        kamera.release()
        cv2.destroyAllWindows()
        yuz_model.close()
        poz_model.close()
        asistan.rapor()


if __name__ == "__main__":
    main()
