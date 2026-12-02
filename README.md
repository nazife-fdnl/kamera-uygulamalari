# Masa Başı Sağlık Asistanı

Laptop kamerasıyla bilgisayar başındaki alışkanlıklarını izleyen ve sağlığın için uyaran bir Python programı.

## Ne yapar?

| Takip ettiği şey | Nasıl ölçer | Ne zaman uyarır |
|---|---|---|
| Kambur oturma | Burun ile omuzlar arasındaki mesafe / omuz genişliği | 10 sn boyunca normal duruşunun belirgin altındaysan |
| Ekrana yakınlık | Yüzünün kamerada ne kadar büyük göründüğü | 8 sn boyunca normalden %25 yakınsan |
| Göz kırpma | Göz kapağı hareketi (yüz modelinin göz kırpma skoru) | Dakikada 10'dan az kırpıyorsan |
| 20-20-20 kuralı | Ekran başında geçen süre | Her 20 dakikada bir |
| Uzun oturma | Kesintisiz ekran başında kalma | 50 dakikada bir (3 dk ekrandan uzaklaşırsan sıfırlanır) |

Uyarılar ekranda, masaüstü bildirimi olarak ve sesli verilir. Çıkışta günlük rapor gösterilir ve `saglik_gunlugu.csv` dosyasına eklenir (Excel'de açılabilir).

## Kurulum

Python 3.9 – 3.12 önerilir.

```bash
pip install -r requirements.txt
python saglik_asistani.py
```

İlk çalıştırmada yapay zeka modelleri (yaklaşık 10 MB) otomatik indirilir.

## Kullanım

1. Program açılınca 5 saniye **dik otur ve ekrana normal mesafede bak**. Bu, senin "doğru duruşunu" öğrenme adımı.
2. Sonra çalışmaya devam et; program seni izler.
3. Kamera penceresi seçiliyken:
   - **K**: yeniden ayarla (oturduğun yeri değiştirdiysen)
   - **S**: sesi aç/kapat
   - **Q**: çık ve raporu gör

## İpuçları

- Kamera **omuzlarını da görmeli**, yoksa duruş takibi çalışmaz (ekranda "omuzlar görünmüyor" yazar). Laptop ekranını biraz geriye yatırmak genelde yeter.
- Yüzün iyi aydınlanmış olsun; arkanda güçlü ışık (pencere) olmasın.
- Eşikleri dosyanın başındaki `AYARLAR` bölümünden değiştirebilirsin.
- macOS'ta Türkçe ses için: Sistem Ayarları → Erişilebilirlik → Seslendirilen İçerik → Sistem sesi kısmından "Yelda" sesini indir.
- macOS'ta model indirirken SSL hatası alırsan: `Applications/Python 3.x/Install Certificates.command` dosyasını çalıştır.

## Geliştirme fikirleri

- Pencere yerine sistem tepsisinde (sağ altta) çalışan arka plan uygulaması
- Haftalık raporu grafikle gösteren bir arayüz (Streamlit)
- Su içme hatırlatıcısı
- Raporu Telegram ile telefona gönderme

## Diğer uygulamalar

Bu repoda MediaPipe ile laptop kamerasını kullanan başka uygulamalar da var:

| Dosya | Ne yapar |
|---|---|
| `saglik_asistani.py` | Masa Başı Sağlık Asistanı (yukarıda anlatılan) |
| `bu_ne.py` | "Bu Ne?": küçük çocuklar için eşya öğrenme; kameraya gösterilen eşyayı tanır ve adını sesli söyler, yeni eşyalar öğretilebilir |
| `el_kumandasi.py` | El işaretleriyle YouTube'u ve bilgisayarı kontrol etme (oynat/durdur, ses, ileri sarma, ekran görüntüsü) |
| `hava_cizim.py` | İşaret parmağıyla havada çizim; renk, silgi, şekil düzeltme ve PNG kaydetme menüsü |
| `kafa_oyunlari.py` | Sadece yüzle oynanan iki oyun: Ağız Kuşu ve Kafa Yarışı |

macOS'ta `.command` dosyalarına çift tıklayarak da başlatabilirsin (önce `python3 -m venv venv && ./venv/bin/pip install -r requirements.txt`).

---
Geliştiren: Nazife Fidanol
