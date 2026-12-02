"""
"Bu Ne?" — Bebekler ve Küçük Çocuklar İçin Eşya Öğrenme
=========================================================
Çocuk bir eşyayı kameraya gösterir ya da parmağıyla işaret eder;
program eşyayı tanır, adını büyük ve renkli harflerle yazar ve sesli söyler:
"Bu bir emzik!"

  Eşyayı ortadaki sarı kutuya göster  -> tanır ve söyler
  Parmağınla bir eşyayı işaret et     -> parmağın ucundaki eşyayı tanır

Yeni eşya öğretme ("+ Yeni eşya öğret" düğmesi ya da O tuşu):
  1. adım: eşyayı tutacağın elini BOŞ göster (2 sn)
  2. adım: eşyayı AYNI elinle tut ve yavaşça çevir (3 sn)
  Program sadece elinin çevresini öğrenir; odayı ve yüzünü öğrenmez.
  Öğrettiğin eşyaları yalnızca elinde bir şey varken arar.

Klavye (pencere seçiliyken):
  O : yeni eşya öğret
  S : sesi aç / kapat
  Q : çık

İlk çalıştırmada tanıma modeli internetten indirilir (yaklaşık 600 MB, bir kez).
"""

import json
import math
import random
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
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
    "guven": 0.40,           # yerleşik eşyalar: bu olasılığın altındakiler söylenmez
    "kararlilik": 3,         # aynı eşya art arda kaç kez görülünce söylensin
    "tekrar_sn": 8,          # aynı eşyayı en erken kaç saniye sonra tekrar söylesin
    "kayip_sn": 2.0,         # eşya en az bu kadar kaybolup geri gelirse yeniden söylenebilir
    "kutu_orani": 0.85,      # sarı kutunun ekran yüksekliğine oranı

    # öğretilen eşyalar
    "ogret_bos_sn": 2.0,     # 1. adım: boş el kaç saniye kaydedilsin
    "ogret_sn": 3.0,         # 2. adım: eşya kaç saniye kaydedilsin
    "hazirlik_sn": 1.2,      # her adımdan önce yerleşmek için bekleme
    "min_ornek": 5,          # öğretme başarılı sayılması için en az kaç iyi eşya görüntüsü
    "ogret_min_benzerlik": 0.80,  # öğretilen eşyaya en az bu kadar benzemeli
    "ogret_fark": 0.02,      # eşyaya, boş ele ve diğer eşyalara göre en az bu kadar daha çok benzemeli
}

KLASOR = Path(__file__).resolve().parent
EL_MODELI = KLASOR / "modeller" / "hand_landmarker.task"
EL_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task")
OGRETILENLER_DOSYASI = KLASOR / "ogretilen_esyalar.json"   # eski "ogretilenler.json" kullanılmaz
CLIP_MODELI = "openai/clip-vit-base-patch32"

# Türkçe ad -> modelin anlayacağı İngilizce tarifler
ESYALAR = {
    "emzik": ["a baby pacifier", "a dummy pacifier for babies"],
    "biberon": ["a baby bottle", "a baby feeding bottle with a nipple"],
    "çıngırak": ["a baby rattle", "a colorful rattle toy"],
    "oyuncak ayı": ["a teddy bear", "a plush teddy bear toy"],
    "oyuncak bebek": ["a baby doll toy", "a toy doll"],
    "top": ["a ball", "a colorful toy ball"],
    "küp": ["toy building blocks", "colorful toy cubes"],
    "oyuncak araba": ["a toy car", "a small toy car"],
    "ördek": ["a yellow rubber duck", "a rubber duck bath toy"],
    "balon": ["a balloon"],
    "kitap": ["a book", "a children's picture book"],
    "boya kalemi": ["crayons", "colored pencils"],
    "kaşık": ["a spoon"],
    "çatal": ["a fork"],
    "bardak": ["a cup", "a drinking glass", "a mug"],
    "tabak": ["a plate"],
    "şişe": ["a water bottle", "a plastic bottle"],
    "muz": ["a banana"],
    "elma": ["an apple"],
    "portakal": ["an orange fruit"],
    "çilek": ["a strawberry"],
    "üzüm": ["grapes"],
    "havuç": ["a carrot"],
    "ekmek": ["bread", "a slice of bread"],
    "yumurta": ["an egg"],
    "ayakkabı": ["a shoe", "a baby shoe"],
    "çorap": ["a sock", "baby socks"],
    "şapka": ["a hat", "a baby hat"],
    "gözlük": ["eyeglasses", "a pair of glasses"],
    "diş fırçası": ["a toothbrush"],
    "tarak": ["a hair comb", "a hairbrush"],
    "havlu": ["a towel"],
    "yastık": ["a pillow"],
    "bez": ["a baby diaper"],
    "telefon": ["a mobile phone", "a smartphone"],
    "kumanda": ["a TV remote control"],
    "anahtar": ["keys", "a set of keys"],
    "saat": ["a clock", "a wrist watch"],
    "kalem": ["a pen", "a pencil"],
    "çiçek": ["a flower"],
    "kedi": ["a cat", "a toy cat"],
    "köpek": ["a dog", "a toy dog"],
    "kuş": ["a bird", "a toy bird"],
    "balık": ["a fish", "a toy fish"],
    "tavşan": ["a rabbit", "a toy bunny"],
}
# Bunlardan biri görünüyorsa hiçbir şey söylenmez
ARKA_PLAN = ["a person's face", "a hand", "an empty hand", "an empty room", "a wall",
             "a ceiling", "a blurry photo", "a dark photo", "a person's body", "a baby's face"]
SABLONLAR = ["a photo of {}.", "a close-up photo of {}.", "a person holding {}."]

EL_BAGLANTILARI = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
RENKLI = [(255, 99, 132), (255, 159, 64), (255, 205, 86), (75, 192, 192), (54, 162, 235),
          (153, 102, 255), (255, 120, 200)]  # RGB


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def tr_buyuk(metin):
    """Türkçe büyük harf: i -> İ, ı -> I"""
    return metin.replace("i", "İ").replace("ı", "I").upper()


def tr_kucuk(metin):
    """Türkçe küçük harf: I -> ı, İ -> i"""
    return metin.replace("I", "ı").replace("İ", "i").lower()


_FONTLAR = {}


def font(boyut):
    """Türkçe harfleri (Ş, İ, Ğ...) içeren kalın bir font."""
    if boyut not in _FONTLAR:
        for aday in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                     "/Library/Fonts/Arial Bold.ttf",
                     "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
                     "/System/Library/Fonts/Supplemental/Arial.ttf",
                     "C:/Windows/Fonts/arialbd.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
            try:
                _FONTLAR[boyut] = ImageFont.truetype(aday, boyut)
                break
            except OSError:
                continue
        else:
            _FONTLAR[boyut] = ImageFont.load_default()
    return _FONTLAR[boyut]


def el_modeli_indir():
    EL_MODELI.parent.mkdir(exist_ok=True)
    if not EL_MODELI.exists():
        print("El modeli indiriliyor...")
        urllib.request.urlretrieve(EL_MODEL_URL, EL_MODELI)
    return str(EL_MODELI)


def ogretilenleri_yukle():
    try:
        return json.loads(OGRETILENLER_DOSYASI.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ogretilenleri_kaydet(veri):
    OGRETILENLER_DOSYASI.write_text(json.dumps(veri), encoding="utf-8")


def mac_penceresi(betik):
    """macOS'ta önde bir soru penceresi açar. Vazgeçilirse None döner."""
    sonuc = subprocess.run(["osascript", "-e", "activate", "-e", betik], capture_output=True, text=True)
    return sonuc.stdout.strip() if sonuc.returncode == 0 else None


def ad_sor():
    if MAC:
        return mac_penceresi(
            'text returned of (display dialog "Yeni eşyanın adını yaz:\\n(örnek: toka, annenin gözlüğü)" '
            'default answer "" with title "Yeni eşya öğret" '
            'buttons {"Vazgeç", "Öğret"} default button "Öğret" cancel button "Vazgeç")') or ""
    return input("Yeni eşyanın adını yaz ve Enter'a bas: ")


def silme_onayi(adlar):
    liste = ", ".join(adlar)
    if MAC:
        return mac_penceresi(
            f'button returned of (display dialog "Öğrettiğin eşyalar silinsin mi?\\n\\n{liste}" '
            'with title "Öğrettiklerimi sil" buttons {"Vazgeç", "Sil"} '
            'default button "Vazgeç" cancel button "Vazgeç")') == "Sil"
    return input(f"Silinsin mi? ({liste}) e/h: ").strip().lower() == "e"


def isaret_ediyor_mu(el):
    """Sadece işaret parmağı uzanmış mı? (bileğe uzaklıkla, elin yönünden bağımsız)"""
    def uzak(uc, eklem):
        return math.dist((el[uc].x, el[uc].y), (el[0].x, el[0].y)) > \
            math.dist((el[eklem].x, el[eklem].y), (el[0].x, el[0].y)) * 1.15
    return uzak(8, 6) and not uzak(12, 10) and not uzak(16, 14) and not uzak(20, 18)


def bakilacak_kutu(el, g, y):
    """Bakılacak kare bölge: işaret ediliyorsa parmağın önü, değilse ekranın ortası."""
    if el is not None and isaret_ediyor_mu(el):
        uc = np.array([el[8].x * g, el[8].y * y])
        kok = np.array([el[5].x * g, el[5].y * y])
        yon = uc - kok
        if np.linalg.norm(yon) > 1:
            yon = yon / np.linalg.norm(yon)
            boy = int(y * 0.38)
            merkez = uc + yon * boy * 0.62
            x1 = int(np.clip(merkez[0] - boy / 2, 0, g - boy))
            y1 = int(np.clip(merkez[1] - boy / 2, 0, y - boy))
            return (x1, y1, x1 + boy, y1 + boy), True, tuple(uc.astype(int))
    boy = int(y * AYARLAR["kutu_orani"])
    x1, y1 = (g - boy) // 2, (y - boy) // 2
    return (x1, y1, x1 + boy, y1 + boy), False, None


def el_kutusu(el, g, y):
    """Elin ve elde tutulan eşyanın bulunduğu kare bölge (odayı ve yüzü büyük ölçüde dışarıda bırakır)."""
    xs = np.array([n.x * g for n in el])
    ys = np.array([n.y * y for n in el])
    el_boyu = max(xs.max() - xs.min(), ys.max() - ys.min(), 60)
    # eşya genelde avuçta ve parmakların önünde durur: merkezi parmaklara doğru kaydır
    avuc = np.array([xs[[0, 5, 9, 13, 17]].mean(), ys[[0, 5, 9, 13, 17]].mean()])
    parmak = np.array([xs[[8, 12, 16]].mean(), ys[[8, 12, 16]].mean()])
    merkez = avuc + (parmak - avuc) * 0.6
    boy = int(min(max(el_boyu * 2.0, 180), min(g, y)))
    x1 = int(np.clip(merkez[0] - boy / 2, 0, g - boy))
    y1 = int(np.clip(merkez[1] - boy / 2, 0, y - boy))
    return x1, y1, x1 + boy, y1 + boy


def ogret_dugmesi(g):
    return g - 262, 12, g - 12, 52


def sil_dugmesi(g):
    return g - 262, 60, g - 12, 92


# ---------------------------------------------------------------------------
# Ses
# ---------------------------------------------------------------------------
class Konusmaci:
    def __init__(self):
        self.acik = True
        self.mesgul = False

    def soyle(self, metin, oncelikli=False):
        if not self.acik or (self.mesgul and not oncelikli):
            return
        threading.Thread(target=self._calis, args=(metin,), daemon=True).start()

    def _calis(self, metin):
        self.mesgul = True
        try:
            if MAC:
                if subprocess.run(["say", "-v", "Yelda", "-r", "150", metin], capture_output=True).returncode != 0:
                    subprocess.run(["say", metin])
            else:
                import pyttsx3
                motor = pyttsx3.init()
                motor.say(metin)
                motor.runAndWait()
        except Exception:
            pass
        self.mesgul = False


# ---------------------------------------------------------------------------
# Görüntü modeli (CLIP) — ayrı iş parçacığında çalışır, görüntü akıcı kalır
# ---------------------------------------------------------------------------
class Tanici:
    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        torch.set_num_threads(4)
        print("Tanıma modeli yükleniyor (ilk seferde indirilir, biraz sürebilir)...")
        self.model = CLIPModel.from_pretrained(CLIP_MODELI).eval()
        self.isleyici = CLIPProcessor.from_pretrained(CLIP_MODELI)

        self.adlar, vektorler = [], []
        for ad, tarifler in list(ESYALAR.items()) + [(None, [a]) for a in ARKA_PLAN]:
            cumleler = [s.format(t) for t in tarifler for s in SABLONLAR]
            v = self._metin(cumleler).mean(axis=0)
            vektorler.append(v / np.linalg.norm(v))
            self.adlar.append(ad)
        self.metin_vek = np.stack(vektorler)

        self._giris = None
        self._kilit = threading.Lock()
        self.sonuc = None      # son sonuç: görüntü vektörleri listesi
        self.etiket = None     # sonucun hangi isteğe ait olduğu
        self.sayac = 0
        threading.Thread(target=self._dongu, daemon=True).start()

    def _tensor(self, cikti):
        """Farklı transformers sürümleri farklı türde sonuç döndürebiliyor."""
        if self.torch.is_tensor(cikti):
            return cikti
        for alan in ("image_embeds", "text_embeds", "pooler_output"):
            if getattr(cikti, alan, None) is not None:
                return getattr(cikti, alan)
        return cikti[0]

    def _metin(self, cumleler):
        with self.torch.no_grad():
            g = self.isleyici(text=cumleler, return_tensors="pt", padding=True)
            v = self._tensor(self.model.get_text_features(**g)).numpy()
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def _goruntuler(self, rgbler):
        with self.torch.no_grad():
            g = self.isleyici(images=[Image.fromarray(r) for r in rgbler], return_tensors="pt")
            v = self._tensor(self.model.get_image_features(**g)).numpy()
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def yerlesik(self, vek):
        """Yerleşik 45 eşyadan hangisi: (ad, olasılık). ad None ise eşya değil."""
        logit = 100.0 * self.metin_vek @ vek
        olas = np.exp(logit - logit.max())
        olas /= olas.sum()
        i = int(np.argmax(olas))
        return self.adlar[i], float(olas[i])

    def bos_mu(self):
        return self._giris is None

    def ver(self, rgbler, etiket):
        with self._kilit:
            self._giris = (rgbler, etiket)

    def _dongu(self):
        while True:
            with self._kilit:
                is_, self._giris = self._giris, None
            if is_ is None:
                time.sleep(0.01)
                continue
            try:
                vekler = self._goruntuler(is_[0])
                self.sonuc, self.etiket = vekler, is_[1]
                self.sayac += 1
            except Exception as hata:
                print("Tanıma hatası:", hata)


def ogretilen_bul(vek, ogretilenler):
    """Elde tutulan bölgenin vektörünü öğretilen eşyalarla karşılaştırır.

    Bir eşya ancak şu durumda kabul edilir:
      - o eşyanın görüntülerine en az 'ogret_min_benzerlik' kadar benziyorsa, ve
      - o eşyaya; boş ele ve diğer öğretilen eşyalara olduğundan
        en az 'ogret_fark' kadar DAHA ÇOK benziyorsa.
    Böylece boş el, yüz ya da başka bir eşya öğretilen eşya sanılmaz.
    """
    def yakin(dizi, k=3):
        b = np.sort(np.asarray(dizi, dtype=np.float32) @ vek)[::-1]
        return float(b[:k].mean())

    tum_bos = [v for k in ogretilenler.values() for v in k["bos"]]
    en_iyi, en_fark, en_skor = None, 0.0, 0.0
    for ad, kayit in ogretilenler.items():
        poz = yakin(kayit["esya"])
        if poz < AYARLAR["ogret_min_benzerlik"]:
            continue
        rakipler = list(tum_bos)
        for diger, dk in ogretilenler.items():
            if diger != ad:
                rakipler += dk["esya"]
        neg = yakin(rakipler) if rakipler else 0.0
        fark = poz - neg
        if fark >= AYARLAR["ogret_fark"] and fark > en_fark:
            en_iyi, en_fark, en_skor = ad, fark, poz
    return en_iyi, en_skor


# ---------------------------------------------------------------------------
# Uygulama
# ---------------------------------------------------------------------------
class Uygulama:
    def __init__(self, tanici):
        self.tanici = tanici
        self.konusmaci = Konusmaci()
        self.ogretilenler = ogretilenleri_yukle()
        self.gecmis = deque(maxlen=AYARLAR["kararlilik"])
        self.soyleme_zamani = {}   # eşya -> en son ne zaman söylendi
        self.son_gorulme = {}      # eşya -> en son ne zaman görüldü
        self.yeniden_geldi = {}    # eşya -> kaybolup geri geldi mi
        self.kart = None           # (ad, başlangıç zamanı)
        self.yildizlar = []
        self.ogrenilenler = []     # bu oturumda tanınan eşyalar
        self.son_sayac = 0
        self.son_verme = 0.0
        self.anlik = None          # ekranda gösterilecek anlık tahmin metni
        self.ogretme = None        # öğretme durumu
        self.mesaj, self.mesaj_bitis = "", 0.0
        self.el_kutu = None

    # --- öğretme -----------------------------------------------------------
    def ogretmeye_basla(self):
        if self.ogretme:
            return
        ad = tr_kucuk(ad_sor().strip())
        if not ad:
            return
        self.ogretme = {"ad": ad, "asama": "bos", "bas": None, "bos": [], "esya": []}
        self.kart, self.yildizlar = None, []
        self.konusmaci.soyle("Önce elini boş göster", oncelikli=True)
        print(f"'{ad}' öğretiliyor. 1. adım: elini BOŞ göster.")

    def ogrettiklerimi_sil(self):
        if not self.ogretilenler:
            self.bildir("Henüz öğretilmiş eşya yok")
            return
        if silme_onayi(list(self.ogretilenler)):
            self.ogretilenler = {}
            ogretilenleri_kaydet(self.ogretilenler)
            self.bildir("Öğretilenler silindi")
            self.konusmaci.soyle("Öğrettiklerini sildim", oncelikli=True)

    def bildir(self, metin):
        self.mesaj, self.mesaj_bitis = metin, time.monotonic() + 3.0

    def _ogretme_kaydi(self, el_vek, simdi):
        o = self.ogretme
        if o["bas"] is None:            # el ilk kez görüldü: hazırlık süresi başlasın
            o["bas"] = simdi + AYARLAR["hazirlik_sn"]
            return
        if simdi < o["bas"]:
            return
        sure = AYARLAR["ogret_bos_sn"] if o["asama"] == "bos" else AYARLAR["ogret_sn"]
        o[o["asama"]].append(el_vek)
        if simdi < o["bas"] + sure:
            return
        if o["asama"] == "bos":
            o["asama"], o["bas"] = "esya", simdi + AYARLAR["hazirlik_sn"] + 0.5
            self.konusmaci.soyle(f"Şimdi {o['ad']} aynı elinle tut ve yavaşça çevir", oncelikli=True)
            print(f"2. adım: '{o['ad']}' eşyasını aynı elinle tut ve yavaşça çevir.")
            return
        self._ogretmeyi_bitir()

    def _ogretmeyi_bitir(self):
        o, self.ogretme = self.ogretme, None
        bos = np.array(o["bos"])
        esya = np.array(o["esya"])
        iyi = []
        if len(bos) >= 3 and len(esya) >= 3:
            # Adil karşılaştırma: her eşya karesini, KENDİSİ HARİÇ diğer eşya karelerinin
            # ortalamasıyla ve boş el karelerinin ortalamasıyla karşılaştır.
            bos_merkez = bos.mean(axis=0)
            bos_merkez /= np.linalg.norm(bos_merkez)
            toplam = esya.sum(axis=0)
            digerleri = toplam[None, :] - esya
            digerleri /= np.linalg.norm(digerleri, axis=1, keepdims=True)
            esyaya = np.sum(esya * digerleri, axis=1)
            bosa = esya @ bos_merkez
            fark = esyaya - bosa
            # Eşya gerçekten gösterildiyse eşya kareleri birbirine, boş ele olduğundan belirgin
            # biçimde daha çok benzer. Gösterilmediyse ikisi aynıdır ve öğretme reddedilir.
            if float(np.median(fark)) >= 0.02:
                iyi = [v for v, f in zip(esya, fark) if f >= 0.01]
        if len(iyi) < AYARLAR["min_ornek"]:
            self.bildir("Eşyayı göremedim, tekrar deneyelim")
            self.konusmaci.soyle("Eşyayı göremedim. Tekrar deneyelim.", oncelikli=True)
            print(f"'{o['ad']}' kaydedilmedi: yeterince net eşya görüntüsü yok ({len(iyi)}).")
            return
        self.ogretilenler[o["ad"]] = {"esya": [v.tolist() for v in iyi], "bos": bos.tolist()}
        ogretilenleri_kaydet(self.ogretilenler)
        self.bildir(f"{o['ad']} öğrenildi!")
        self.konusmaci.soyle(f"Tamam, {o['ad']} öğrendim!", oncelikli=True)
        print(f"'{o['ad']}' öğrenildi ({len(iyi)} eşya, {len(bos)} boş el görüntüsü).")

    # --- her kare ----------------------------------------------------------
    def guncelle(self, kare, el, simdi):
        g, y = kare.shape[1], kare.shape[0]
        kutu, isaret, uc = bakilacak_kutu(el, g, y)
        # El varsa ve işaret etmiyorsa: elde tutulan eşyanın bölgesi
        self.el_kutu = el_kutusu(el, g, y) if (el is not None and not isaret) else None

        if self.tanici.bos_mu() and simdi - self.son_verme > 0.15:
            parcalar, etiket = [], {"zaman": simdi, "el_var": self.el_kutu is not None}
            if self.ogretme:
                if self.el_kutu is not None:
                    x1, y1, x2, y2 = self.el_kutu
                    parcalar = [cv2.cvtColor(kare[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)]
            else:
                x1, y1, x2, y2 = kutu
                parcalar = [cv2.cvtColor(kare[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)]
                if self.el_kutu is not None and self.ogretilenler:
                    x1, y1, x2, y2 = self.el_kutu
                    parcalar.append(cv2.cvtColor(kare[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            if parcalar:
                self.tanici.ver(parcalar, etiket)
                self.son_verme = simdi

        if self.tanici.sayac != self.son_sayac:
            self.son_sayac = self.tanici.sayac
            vekler, etiket = self.tanici.sonuc, self.tanici.etiket
            if self.ogretme:
                if etiket["el_var"] and len(vekler) == 1:
                    self._ogretme_kaydi(vekler[0], simdi)
            elif len(vekler) >= 1:
                self._tani(vekler, simdi)
        return kutu, isaret, uc

    def _tani(self, vekler, simdi):
        etiket = None
        # 1) Elde bir şey varsa önce öğretilen eşyalara bak (yalnızca el bölgesiyle)
        if len(vekler) == 2:
            ad, skor = ogretilen_bul(vekler[1], self.ogretilenler)
            if ad:
                etiket = ad
                self.anlik = f"{ad}  (öğretilen, %{skor * 100:.0f})"
        # 2) Yoksa yerleşik 45 eşyaya bak
        if etiket is None:
            ad, olas = self.tanici.yerlesik(vekler[0])
            self.anlik = f"{ad or '—'}  (%{olas * 100:.0f})"
            if ad and olas >= AYARLAR["guven"]:
                etiket = ad
        if etiket:
            onceki = self.son_gorulme.get(etiket)
            if onceki is None or simdi - onceki >= AYARLAR["kayip_sn"]:
                self.yeniden_geldi[etiket] = True
            self.son_gorulme[etiket] = simdi
        self.gecmis.append(etiket)
        self._karar(simdi)

    def _karar(self, simdi):
        if len(self.gecmis) < self.gecmis.maxlen:
            return
        ad = self.gecmis[-1]
        if ad is None or any(a != ad for a in self.gecmis):
            return
        # Eşya kamerada durdukça tekrar söyleme; kaybolup geri gelirse ve
        # son söyleyişin üzerinden yeterli süre geçtiyse yeniden söyle.
        if not self.yeniden_geldi.get(ad, False):
            return
        if simdi - self.soyleme_zamani.get(ad, -1e9) < AYARLAR["tekrar_sn"]:
            return
        self.yeniden_geldi[ad] = False
        self.soyleme_zamani[ad] = simdi
        self.kart = (ad, simdi)
        if ad not in self.ogrenilenler:
            self.ogrenilenler.append(ad)
        self.konusmaci.soyle(f"Bu bir {ad}!")
        self._yildiz_patlat()

    def _yildiz_patlat(self):
        for _ in range(60):
            aci = random.uniform(0, 2 * math.pi)
            hiz = random.uniform(150, 520)
            self.yildizlar.append({"x": 0.5, "y": 0.62, "vx": math.cos(aci) * hiz, "vy": math.sin(aci) * hiz - 250,
                                   "renk": random.choice(RENKLI), "omur": random.uniform(1.0, 1.8), "yas": 0.0,
                                   "boy": random.randint(6, 13)})

    # --- ekran -------------------------------------------------------------
    def ciz(self, kare, el, kutu, isaret, uc, simdi, dt):
        g, y = kare.shape[1], kare.shape[0]
        x1, y1, x2, y2 = kutu
        ogretiyor = self.ogretme is not None

        # bakılan bölgenin dışını hafif karart
        ekran = (kare * 0.55).astype(np.uint8)
        acik = self.el_kutu if (ogretiyor and self.el_kutu) else kutu
        ax1, ay1, ax2, ay2 = acik
        ekran[ay1:ay2, ax1:ax2] = kare[ay1:ay2, ax1:ax2]

        if el is not None:
            noktalar = [(int(n.x * g), int(n.y * y)) for n in el]
            for a, b in EL_BAGLANTILARI:
                cv2.line(ekran, noktalar[a], noktalar[b], (230, 230, 230), 2, cv2.LINE_AA)
        if isaret and uc and not ogretiyor:
            cv2.arrowedLine(ekran, uc, ((x1 + x2) // 2, (y1 + y2) // 2), (60, 220, 255), 4,
                            cv2.LINE_AA, tipLength=0.08)

        img = Image.fromarray(cv2.cvtColor(ekran, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")

        if ogretiyor:
            self._ogretme_ekrani(d, g, y, simdi)
        else:
            d.rounded_rectangle([x1, y1, x2, y2], radius=28, outline=(255, 205, 60), width=7)
            if not isaret:
                self._yazi(d, "Buraya göster", (x1 + x2) // 2, max(4, y1 - 46), 28, (255, 205, 60))
            if self.el_kutu is not None and self.ogretilenler:
                ex1, ey1, ex2, ey2 = self.el_kutu
                d.rounded_rectangle([ex1, ey1, ex2, ey2], radius=18, outline=(120, 220, 140, 160), width=3)

        if not ogretiyor:
            self._yildizlari_ciz(d, g, y, dt)
            self._karti_ciz(d, g, y, simdi)

        # sol üst: öğrendiklerimiz ve anlık tahmin
        if self.ogrenilenler:
            metin = "Öğrendiklerimiz: " + ", ".join(self.ogrenilenler[-8:])
            d.rounded_rectangle([12, 12, 24 + d.textlength(metin, font=font(20)), 50], radius=12,
                                fill=(0, 0, 0, 140))
            d.text((18, 18), metin, font=font(20), fill=(255, 255, 255))
        if self.anlik and not ogretiyor:
            d.text((18, 60), f"Görüyorum: {self.anlik}", font=font(16), fill=(220, 220, 220))
        if self.ogretilenler:
            d.text((18, 84), "Öğrettiklerin: " + ", ".join(self.ogretilenler), font=font(16),
                   fill=(150, 230, 170))

        # sağ üst: düğmeler
        bx1, by1, bx2, by2 = ogret_dugmesi(g)
        d.rounded_rectangle([bx1, by1, bx2, by2], radius=14, fill=(90, 190, 120, 230),
                            outline=(255, 255, 255), width=2)
        self._yazi(d, "+ Yeni eşya öğret", (bx1 + bx2) // 2, by1 + 11, 20, (255, 255, 255), golge=False)
        if self.ogretilenler:
            sx1, sy1, sx2, sy2 = sil_dugmesi(g)
            d.rounded_rectangle([sx1, sy1, sx2, sy2], radius=12, fill=(70, 70, 70, 200))
            self._yazi(d, "Öğrettiklerimi sil", (sx1 + sx2) // 2, sy1 + 7, 16, (230, 230, 230), golge=False)
        if not self.konusmaci.acik:
            d.text((g - 130, 100), "Ses kapalı", font=font(18), fill=(255, 120, 120))

        # bilgi mesajı
        if self.mesaj and simdi < self.mesaj_bitis:
            w = d.textlength(self.mesaj, font=font(30))
            d.rounded_rectangle([(g - w) / 2 - 24, y / 2 - 34, (g + w) / 2 + 24, y / 2 + 26], radius=16,
                                fill=(30, 110, 230, 230))
            self._yazi(d, self.mesaj, g // 2, int(y / 2 - 22), 30, (255, 255, 255), golge=False)

        # ipucu
        d.rounded_rectangle([12, y - 34, g - 12, y - 6], radius=10, fill=(0, 0, 0, 120))
        d.text((24, y - 30), "Eşyayı kutuya göster ya da parmağınla işaret et     O: öğret    S: ses    Q: çık",
               font=font(16), fill=(230, 230, 230))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _ogretme_ekrani(self, d, g, y, simdi):
        o = self.ogretme
        yesil = (90, 210, 120)
        if self.el_kutu is not None:
            ex1, ey1, ex2, ey2 = self.el_kutu
            d.rounded_rectangle([ex1, ey1, ex2, ey2], radius=22, outline=yesil, width=7)
        adim = "1/2" if o["asama"] == "bos" else "2/2"
        if o["asama"] == "bos":
            baslik = "Elini BOŞ göster"
        else:
            baslik = f"Şimdi {tr_buyuk(o['ad'])} aynı elinle tut ve yavaşça çevir"
        if self.el_kutu is None:
            alt = "Elini göremiyorum, kameraya göster"
            oran = 0.0
        elif o["bas"] is None or simdi < o["bas"]:
            alt = "Hazırlan..."
            oran = 0.0
        else:
            sure = AYARLAR["ogret_bos_sn"] if o["asama"] == "bos" else AYARLAR["ogret_sn"]
            oran = min(1.0, (simdi - o["bas"]) / sure)
            alt = "Kaydediyorum..."
        kw = min(g - 80, 820)
        kx = (g - kw) // 2
        d.rounded_rectangle([kx, 110, kx + kw, 230], radius=20, fill=(20, 60, 30, 220), outline=yesil, width=4)
        self._yazi(d, f"{adim}  {baslik}", g // 2, 124, 30, (255, 255, 255), golge=False)
        self._yazi(d, alt, g // 2, 166, 22, (200, 240, 200), golge=False)
        d.rounded_rectangle([kx + 30, 204, kx + kw - 30, 216], radius=6, fill=(255, 255, 255, 60))
        if oran > 0:
            d.rounded_rectangle([kx + 30, 204, kx + 30 + int((kw - 60) * oran), 216], radius=6, fill=yesil)

    def _yildizlari_ciz(self, d, g, y, dt):
        hayatta = []
        for s in self.yildizlar:
            s["yas"] += dt
            if s["yas"] < s["omur"]:
                s["vy"] += 600 * dt
                s["x"] += s["vx"] * dt / g
                s["y"] += s["vy"] * dt / y
                b = s["boy"] * (1 - s["yas"] / s["omur"] * 0.5)
                d.regular_polygon((s["x"] * g, s["y"] * y, b), 5, rotation=s["yas"] * 200, fill=s["renk"])
                hayatta.append(s)
        self.yildizlar = hayatta

    def _karti_ciz(self, d, g, y, simdi):
        if not self.kart or simdi - self.kart[1] >= 4.5:
            return
        ad, bas = self.kart
        olcek = min(1.0, (simdi - bas) / 0.25)
        kw, kh = int(g * 0.62 * olcek), int(178 * olcek)
        if kw <= 40:
            return
        kx, ky = (g - kw) // 2, y - kh - 40
        d.rounded_rectangle([kx + 6, ky + 8, kx + kw + 6, ky + kh + 8], radius=40, fill=(0, 0, 0, 90))
        d.rounded_rectangle([kx, ky, kx + kw, ky + kh], radius=40, fill=(255, 255, 255, 245),
                            outline=RENKLI[sum(map(ord, ad)) % len(RENKLI)], width=8)
        if olcek >= 1.0:
            self._yazi(d, "Bu bir...", g // 2, ky + 10, 28, (120, 120, 120), golge=False)
            boyut = 88 if len(ad) <= 14 else 64
            self._renkli_kelime(d, tr_buyuk(ad), g // 2, ky + 62, boyut)

    @staticmethod
    def _yazi(d, metin, x, y, boyut, renk, golge=True):
        f = font(boyut)
        w = d.textlength(metin, font=f)
        if golge:
            d.text((x - w / 2 + 2, y + 2), metin, font=f, fill=(0, 0, 0, 180))
        d.text((x - w / 2, y), metin, font=f, fill=renk)

    @staticmethod
    def _renkli_kelime(d, kelime, x, y, boyut):
        """Her harf ayrı renkte: çocukların dikkatini çeker."""
        f = font(boyut)
        cx = x - d.textlength(kelime, font=f) / 2
        for i, harf in enumerate(kelime):
            d.text((cx, y), harf, font=f, fill=RENKLI[i % len(RENKLI)])
            cx += d.textlength(harf, font=f)


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------
def main():
    tanici = Tanici()
    el_model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=el_modeli_indir()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    ))
    kamera = cv2.VideoCapture(AYARLAR["kamera_no"])
    if not kamera.isOpened():
        print("Kamera açılamadı. AYARLAR içindeki 'kamera_no' değerini 1 yapmayı dene.")
        return
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    uygulama = Uygulama(tanici)
    pencere = "Bu Ne"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    tik = {"ogret": False, "sil": False, "g": 1280, "x": 1.0}

    def fare(olay, x, y, *_):
        if olay != cv2.EVENT_LBUTTONUP:
            return
        g = tik["g"]
        for ad, kutu in (("ogret", ogret_dugmesi(g)), ("sil", sil_dugmesi(g))):
            if kutu[0] <= x <= kutu[2] and kutu[1] <= y <= kutu[3]:
                tik[ad] = True

    cv2.setMouseCallback(pencere, fare)
    print("Hazır! Bir eşyayı sarı kutuya göster.")
    uygulama.konusmaci.soyle("Merhaba! Bana bir şey göster.")

    onceki = time.monotonic()
    son_ts = 0
    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                print("Kameradan görüntü alınamıyor.")
                break
            kare = cv2.flip(kare, 1)
            tik["g"] = kare.shape[1]
            simdi = time.monotonic()
            dt = min(0.05, simdi - onceki)
            onceki = simdi
            ts = max(int(simdi * 1000), son_ts + 1)
            son_ts = ts
            sonuc = el_model.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)), ts)
            el = sonuc.hand_landmarks[0] if sonuc.hand_landmarks else None

            kutu, isaret, uc = uygulama.guncelle(kare, el, simdi)
            cv2.imshow(pencere, uygulama.ciz(kare, el, kutu, isaret, uc, simdi, dt))

            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), ord("Q"), 27):
                break
            if tus in (ord("o"), ord("O")) or tik["ogret"]:
                tik["ogret"] = False
                uygulama.ogretmeye_basla()
            if tik["sil"]:
                tik["sil"] = False
                uygulama.ogrettiklerimi_sil()
            if tus in (ord("s"), ord("S")):
                uygulama.konusmaci.acik = not uygulama.konusmaci.acik
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        kamera.release()
        cv2.destroyAllWindows()
        el_model.close()


if __name__ == "__main__":
    main()
