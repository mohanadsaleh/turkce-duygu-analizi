# BERTurk LoRA ile Türkçe Duygu Analizi

Bu proje, Türkçe metinleri `negatif`, `nötr` ve `pozitif` duygu sınıflarına ayırmak için BERTurk tabanlı bir duygu analizi deneyi sunar. Temel model olarak `dbmdz/bert-base-turkish-cased` kullanılır ve modelin tamamını yeniden eğitmek yerine PEFT/LoRA yöntemiyle daha az parametre eğitilir.

Projede eğitim betiği, tahmin yardımcı fonksiyonu ve Streamlit tabanlı basit bir demo arayüzü bulunur. Eğitim tamamlandığında LoRA adapter dosyaları yerel olarak üretilir; büyük model ağırlıkları, checkpoint dosyaları, sanal ortam ve kişisel/gizli yapılandırmalar GitHub reposuna dahil edilmez.

## Özellikler

- BERTurk üzerinde LoRA ile parametre verimli ince ayar
- Türkçe duygu sınıflandırması: negatif, nötr, pozitif
- Hugging Face veri seti ile küçük ve dengeli eğitim örneklemi
- Streamlit ile etkileşimli demo arayüzü
- LoRA ve full fine-tuning yaklaşımını karşılaştıran görsel analiz
- Eğitim sonrasında örnek tahmin sonuçlarını CSV olarak üretme

## Proje Yapısı

```text
lora_berturk_sentiment/
├── app.py
├── predict.py
├── train_lora.py
├── requirements.txt
├── README.md
├── report_tr.md
└── results/
```

Önemli dosyalar:

- `app.py`: Streamlit arayüzünü çalıştırır.
- `predict.py`: Eğitilmiş LoRA adapteri varsa onu, yoksa kontrollü hata/fallback akışını kullanarak tahmin yapar.
- `train_lora.py`: Veri setini yükler, LoRA yapılandırmasını kurar, modeli eğitir ve sonuçları üretir.
- `requirements.txt`: Gerekli Python paketlerini listeler.
- `report_tr.md`: Projeyi Türkçe akademik rapor formatında açıklar.

## Güvenlik ve Paylaşım Notu

GitHub paylaşımı için aşağıdaki dosyalar repoya alınmaz:

- `.env` ve benzeri gizli yapılandırma dosyaları
- `venv/` sanal ortamı
- `__pycache__/` cache dosyaları
- `saved_model/` içindeki model adapterleri ve tokenizer çıktıları
- `training_outputs/` checkpoint klasörü
- `*.safetensors`, `*.pt`, `*.pth`, `*.bin` gibi büyük model/ağırlık dosyaları
- Eğitimden üretilen `results/*.csv` çıktıları

Bu dosyalar eğitim veya yerel deneme sırasında yeniden oluşturulabilir.

## Kurulum

Önce proje klasörüne girin:

```powershell
cd lora_berturk_sentiment
```

Sanal ortam oluşturup bağımlılıkları yükleyin:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

CUDA destekli ekran kartı kullanıyorsanız PyTorch kurulumunu kendi sisteminize uygun komutla yapmanız gerekebilir.

## Eğitim

LoRA adapterini eğitmek için:

```powershell
python train_lora.py
```

Bu komut:

- `winvoker/turkish-sentiment-analysis-dataset` veri setini indirir.
- Eğitim için 3000, test için 500 örnek kullanır.
- BERTurk modelinin `query` ve `value` modüllerine LoRA adapterleri ekler.
- Accuracy ve weighted F1-score metriklerini hesaplar.
- Adapter dosyalarını `saved_model/` klasörüne yazar.
- Örnek tahmin sonuçlarını `results/sample_results.csv` olarak üretir.

## Streamlit Uygulamasını Çalıştırma

```powershell
streamlit run app.py
```

Arayüzde Türkçe bir cümle girerek duygu tahmini alınabilir. Örnek cümleler:

- `Bu ürün gerçekten çok güzel.`
- `Hizmetten hiç memnun kalmadım.`
- `Film ortalama seviyedeydi.`

## Model Yaklaşımı

LoRA, büyük model ağırlıklarını doğrudan güncellemek yerine belirli katmanlara küçük eğitilebilir matrisler ekler. Bu projede BERTurk modelinin tamamını eğitmek yerine LoRA adapterleri ve sınıflandırıcı katmanı güncellenir. Bu yaklaşım, özellikle sınırlı donanımla deneme yapmak için full fine-tuning yöntemine göre daha pratiktir.

## Lisans

Bu repoda açık kaynak lisansı belirtilmemiştir. Kullanım ve dağıtım koşulları için repo sahibinden izin alınmalıdır.
