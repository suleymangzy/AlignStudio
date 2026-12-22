# AlignStudio

AlignStudio, Qwen2.5-3B tabanlı altı gelişmiş hizalama adaptörünü tek sayfada
karşılaştıran yerel bir deney arayüzüdür. IFD ve GP varyantlarındaki GRPO, DPO
ve R-DPO modellerinden herhangi ikisi, aynı model iki kez dâhil, seçilebilir.

## Çalıştırma

Python 3.11 ortamında CUDA uyumlu PyTorch, 4-bit `bitsandbytes` ve diğer
bağımlılıkları kurun; Qwen/Qwen2.5-3B önceden yerel Hugging Face önbelleğinde
bulunmalıdır:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Tarayıcıda `http://127.0.0.1:8000` adresini açın. IDE'de `app.py` çalıştırılıp
aynı işlem durdurularak sunucu kapatılabilir. Model dosyaları indirilmez;
grafikler için Chart.js ve yazı tipleri CDN'den yüklenir. Chart.js kullanılamazsa
ölçümler tabloda görüntülenmeye devam eder.

Adaptörler sırasıyla `checkpoints` ve komşu
`gp-sft-alignment\outputs\checkpoints` altında aranır. `alignment` ve
`alingment` alt klasörleri desteklenir; komşu projenin `gp-sft-alingment`
yazımı da kabul edilir. Eksik adaptörler seçilemez ve açıkça gösterilir.
Uygulama yalnızca seçilen gelişmiş adaptörleri yükler; SFT adaptörü veya
ayrı bir hakem modeli gerektirmez.

## Deney akışı

1. İki modeli seçin, aynı görevi girin ve karşılaştırmayı başlatın.
2. Yanıtlar tek 4-bit NF4 taban model üzerinde sırayla akarken görüntülenir.
3. Token sayısı, karakter sayısı, üretim süresi, token/s hızı ve EOS durumu
   ölçülür. Grafikler sadece mevcut deneye aittir.
4. Yanıtları görev uygunluğu, doğruluk ve tutarlılık, kapsam, açıklık ve düzen
   açısından **kendiniz** 1–5 puanlayın. Her model için eşit ağırlıklı ortalama
   hesaplanır. Doğruluk iddialarını gerektiğinde bağımsız kaynaklarla kontrol
   edin; bu puanlar otomatik hakem sonucu veya nesnel kalite garantisi değildir.
5. **Model seç** düğmesi geçici içeriği temizler ve başlangıca döner.

İstem, yanıt, ölçüm ve puanlar dosyaya, veritabanına veya tarayıcı depolamasına
kaydedilmez; sunucu yeniden başlatıldığında veya sayfa kapatıldığında sonuçlar
korunmaz. Önceki sürümlerin oluşturmuş olabileceği dosyalar otomatik silinmez.
Uygulama kritik kararlar için bağımsız uzman değerlendirmesinin yerine geçmez.

## Ölçüm ve tekrarlanabilirlik

- Her iki üretimde `seed=42`, sıcaklık `0.7`, `top_p=0.9` ve en fazla 512 yeni
  token kullanılır. İstemler eğitimdeki `### Instruction` / `### Response`
  biçimine sarılır. Aynı seed farklı donanım ve yazılım sürümlerinde bit düzeyinde
  aynı sonucu garanti etmez.
- Token sayısına üretilen EOS dâhildir. Süre, modelin üretim çağrısını kapsar;
  ilk modelin ve adaptörlerin yükleme süresini kapsamaz. Hız token/saniyedir.
  EOS görülmezse üretim token sınırında bitmiş olarak gösterilir.
- Süre ve hız sistem yüküne göre değişir; tek bir örnek, yöntemlerin genel kalite
  veya performans farkını kanıtlamaz. Başvuru yanıtı veya doğrulanmış hakem
  olmadan otomatik doğruluk puanı ya da SFT referanslı KL raporlanmaz.
