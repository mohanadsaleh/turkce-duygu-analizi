# BERTurk LoRA ile Türkçe Duygu Analizi

Bu klasör, Türkçe metinleri `negatif`, `nötr` ve `pozitif` duygu sınıflarına ayıran BERTurk + LoRA projesinin kaynak kodlarını içerir.

## Dosyalar

- `app.py`: Streamlit demo arayüzü.
- `predict.py`: Eğitilmiş LoRA adapteri ile tahmin fonksiyonları.
- `train_lora.py`: Veri setini yükleyen, LoRA adapterlerini eğiten ve metrikleri üreten eğitim betiği.
- `requirements.txt`: Python bağımlılıkları.
- `report_tr.md`: Türkçe proje raporu.
- `results/`: Eğitimden sonra örnek CSV çıktıları burada üretilir.
- `saved_model/`: Eğitimden sonra LoRA adapter dosyaları burada üretilir.

`saved_model/`, `training_outputs/`, sanal ortam dosyaları ve büyük model ağırlıkları GitHub paylaşımına dahil edilmez. Bu dosyalar yerel eğitim sırasında tekrar oluşturulur.

## Kurulum

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Eğitim

```powershell
python train_lora.py
```

Eğitim betiği `winvoker/turkish-sentiment-analysis-dataset` veri setini kullanır. Hafif bir yerel deney için 3000 eğitim ve 500 test örneği seçilir.

## Uygulama

```powershell
streamlit run app.py
```

Örnek cümleler:

- `Bu ürün gerçekten çok güzel.`
- `Hizmetten hiç memnun kalmadım.`
- `Film ortalama seviyedeydi.`

## Kısa Açıklama

LoRA, BERTurk modelinin tüm ağırlıklarını güncellemek yerine belirli katmanlara küçük eğitilebilir adapterler ekler. Bu projede `query` ve `value` modülleri hedeflenmiştir. Böylece sınırlı donanımla daha pratik bir fine-tuning deneyi yapılabilir.
