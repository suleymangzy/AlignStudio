# AlignStudio

AlignStudio, tez çalışmasının Qwen2.5-3B tabanlı canlı karşılaştırma laboratuvarıdır.

## Kurulum

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

Uygulama `http://127.0.0.1:8000` adresinde açılır.

## Mimari

- Tek 4-bit NF4 Qwen2.5-3B modeli bellekte tutulur.
- PEFT LoRA adaptörleri `set_adapter()` ile değiştirilir.
- Tüm `from_pretrained` çağrıları `local_files_only=True` kullanır.
- Adaptörler `./checkpoints` ve `../gp-sft-alignment/outputs/checkpoints` altından otomatik bulunur.
- `seed=42`, maksimum yeni token 512'dedir.
- Karşılaştırma tek model üzerinde sırayla çalışır; canlı KL, üretilen token bağlamlarında ilgili IFD veya GP SFT adaptörüne göre hesaplanır.
- Araştırma verileri mevcut tez çıktılarından alınmıştır; canlı hakem takası yapılmaz.

## DPO tercih dışa aktarımı

Split-View yanıtlarından birini seçin. Oturum tercihleri `/api/preferences/export/jsonl` üzerinden
`{"prompt","chosen","rejected"}` JSONL, Markdown raporu ise `/api/preferences/export/markdown` üzerinden indirilebilir.

## Etik kapsam

Canlı model bilgilendirici ve karar desteklidir; kritik alanlarda profesyonel kontrol gerektirir.
