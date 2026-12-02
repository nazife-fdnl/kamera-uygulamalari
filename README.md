# Kamera Uygulamaları (MediaPipe)

> **English:** Five Python desktop apps that use a laptop webcam and Google MediaPipe: a desk health assistant, an object-learning game for toddlers, gesture-based computer control, air drawing and face-controlled games.

Laptop kamerasını ve Google **MediaPipe** modellerini kullanan beş Python uygulaması:

| Dosya | Uygulama | Ne yapar |
|---|---|---|
| `saglik_asistani.py` | **Masa Başı Sağlık Asistanı** | Kambur oturma, ekrana yakınlık, göz kırpma ve uzun oturmayı izleyip uyarır (aşağıda ayrıntılı) |
| `bu_ne.py` | **Bu Ne?** | Küçük çocuklar için eşya öğrenme: kameraya gösterilen eşyayı tanır ve adını sesli söyler, yeni eşyalar öğretilebilir |
| `el_kumandasi.py` | **El Kumandası** | El işaretleriyle YouTube'u ve bilgisayarı kontrol etme (oynat/durdur, ses, ileri sarma, ekran görüntüsü) |
| `hava_cizim.py` | **Havada Çizim** | İşaret parmağıyla havada çizim; renk, silgi, şekil düzeltme ve PNG kaydetme menüsü |
| `kafa_oyunlari.py` | **Kafa Oyunları** | Sadece yüzle oynanan iki oyun: Ağız Kuşu ve Kafa Yarışı |

## Kurulum

Python 3.9 – 3.12 önerilir.

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python saglik_asistani.py         # ya da başka bir uygulama
```

macOS'ta `.command` dosyalarına çift tıklayarak da başlatabilirsin (yukarıdaki `venv` klasörünü kullanırlar).

**Modeller:** Kullanılan MediaPipe modelleri (`face_landmarker`, `pose_landmarker_lite`, `hand_landmarker`, `gesture_recognizer`; toplam yaklaşık 25 MB) repoda `modeller/` klasöründe bulunur. Her uygulama, modeli bulamazsa Google'ın MediaPipe sunucusundan otomatik olarak indirir.

**"Bu Ne?" için ek paketler:** Eşya tanıma için CLIP modeli (`openai/clip-vit-base-patch32`) kullanılır. Bunun için ayrıca `pip install torch transformers` gerekir; model ilk çalıştırmada Hugging Face'ten indirilir (yaklaşık 600 MB, bir kez).

## Masa Başı Sağlık Asistanı

Laptop kamerasıyla bilgisayar başındaki alışkanlıklarını izleyen ve sağlığın için uyaran program.

### Ne yapar?

| Takip ettiği şey | Nasıl ölçer | Ne zaman uyarır |
|---|---|---|
| Kambur oturma | Burun ile omuzlar arasındaki mesafe / omuz genişliği | 10 sn boyunca normal duruşunun belirgin altındaysan |
| Ekrana yakınlık | Yüzünün kamerada ne kadar büyük göründüğü | 8 sn boyunca normalden %25 yakınsan |
| Göz kırpma | Göz kapağı hareketi (yüz modelinin göz kırpma skoru) | Dakikada 10'dan az kırpıyorsan |
| 20-20-20 kuralı | Ekran başında geçen süre | Her 20 dakikada bir |
| Uzun oturma | Kesintisiz ekran başında kalma | 50 dakikada bir (3 dk ekrandan uzaklaşırsan sıfırlanır) |

Uyarılar ekranda, masaüstü bildirimi olarak ve sesli verilir. Çıkışta günlük rapor gösterilir ve `saglik_gunlugu.csv` dosyasına eklenir (Excel'de açılabilir).

### Çalıştırma

```bash
python saglik_asistani.py
```

Gerekli modeller (`face_landmarker.task`, `pose_landmarker_lite.task`) `modeller/` klasöründe hazır gelir; silinmişse ilk çalıştırmada otomatik olarak yeniden indirilir.

### Kullanım

1. Program açılınca 5 saniye **dik otur ve ekrana normal mesafede bak**. Bu, senin "doğru duruşunu" öğrenme adımı.
2. Sonra çalışmaya devam et; program seni izler.
3. Kamera penceresi seçiliyken:
   - **K**: yeniden ayarla (oturduğun yeri değiştirdiysen)
   - **S**: sesi aç/kapat
   - **Q**: çık ve raporu gör

### İpuçları

- Kamera **omuzlarını da görmeli**, yoksa duruş takibi çalışmaz (ekranda "omuzlar görünmüyor" yazar). Laptop ekranını biraz geriye yatırmak genelde yeter.
- Yüzün iyi aydınlanmış olsun; arkanda güçlü ışık (pencere) olmasın.
- Eşikleri dosyanın başındaki `AYARLAR` bölümünden değiştirebilirsin.
- macOS'ta Türkçe ses için: Sistem Ayarları → Erişilebilirlik → Seslendirilen İçerik → Sistem sesi kısmından "Yelda" sesini indir.
- macOS'ta (model yeniden indirilirken) SSL hatası alırsan: `Applications/Python 3.x/Install Certificates.command` dosyasını çalıştır.

### Geliştirme fikirleri

- Pencere yerine sistem tepsisinde (sağ altta) çalışan arka plan uygulaması
- Haftalık raporu grafikle gösteren bir arayüz (Streamlit)
- Su içme hatırlatıcısı
- Raporu Telegram ile telefona gönderme

---
Geliştiren: [Nazife Fidanol](https://nazife-fdnl.github.io/) · Lisans: [MIT](LICENSE)
