# BERTurk Üzerinde LoRA ile Parametre Verimli Türkçe Duygu Analizi

## Giriş

Bu projede Türkçe metinlerin duygu sınıfını tahmin etmek için BERTurk modeli kullanılmıştır. Çalışmanın ana fikri, büyük bir dil modelinin tamamını eğitmek yerine LoRA yöntemiyle daha az parametre eğiterek benzer bir ince ayar süreci oluşturmaktır.

## Problem Tanımı

Duygu analizi, bir metnin olumlu, olumsuz veya nötr olduğunu belirleme problemidir. Türkçe için bu görevde ek zorluklar vardır. Türkçede ekler, kelime biçimleri ve bağlam anlamı sınıflandırmayı etkileyebilir. Bu nedenle Türkçe üzerinde önceden eğitilmiş bir model kullanmak faydalıdır.

## Yöntem

Projede temel model olarak `dbmdz/bert-base-turkish-cased` seçilmiştir. Veri seti Hugging Face üzerinden alınır ve eğitim süresini azaltmak için küçük bir örneklem kullanılır. Daha sonra model, PEFT kütüphanesi ile LoRA adapterleri eklenerek eğitilir.

## Kullanılan Model ve Veri Seti

Kullanılan model BERTurk tabanlıdır ve Türkçe metinler üzerinde önceden eğitilmiştir. Veri seti olarak `winvoker/turkish-sentiment-analysis-dataset` kullanılmıştır. Veri setinde `negative`, `neutral/notr` ve `positive` sınıfları bulunur. Projede eğitim için 3000, test için 500 örnek alınacak şekilde hafif bir deney düzeni kurulmuştur. Örnekler, sınıfların daha dengeli temsil edilmesi için olabildiğince eşit seçilir.

## LoRA Yaklaşımı

LoRA, büyük model ağırlıklarını doğrudan değiştirmek yerine bazı katmanlara küçük eğitilebilir matrisler ekler. Bu projede BERT katmanlarındaki `query` ve `value` modülleri hedeflenmiştir. Böylece modelin tamamını eğitmek yerine yalnızca LoRA adapterleri ve sınıflandırıcı katmanı güncellenir.

## Deneysel Süreç

Önce veri seti yüklenir ve etiketler ortak bir formata çevrilir. Metinler tokenizer ile modele uygun hale getirilir. Kısa demo cümlelerinde daha tutarlı sonuç almak için eğitim verisine az sayıda elle etiketlenmiş basit Türkçe cümle de eklenir. Daha sonra LoRA yapılandırması uygulanır ve model 2 epoch eğitilir. Eğitimden sonra accuracy ve weighted F1-score hesaplanır. Sonuçlar `results/sample_results.csv` dosyasına yazılır.

## Sonuçlar

Bu raporda sahte sayısal sonuç verilmemiştir. Gerçek accuracy ve F1 değerleri `python train_lora.py` komutu çalıştırıldığında üretilir. Eğitim tamamlandıktan sonra hem metrikler terminalde yazdırılır hem de örnek tahminlerle birlikte `results/sample_results.csv` dosyasına kaydedilir.

## Değerlendirme

LoRA kullanımı, özellikle yerel bilgisayarda eğitim yapmak isteyen öğrenciler için daha pratik bir yöntemdir. Full fine-tuning daha fazla bellek ve zaman isterken LoRA daha az eğitilebilir parametreyle çalışır. Bu projede QLoRA eğitilmemiştir. QLoRA yalnızca teorik olarak, daha büyük modellerde 4-bit nicemleme ile bellek kullanımını azaltan bir yaklaşım olarak karşılaştırılmıştır.

## Sonuç

Bu proje, BERTurk modelinin Türkçe duygu analizi görevine LoRA ile nasıl uyarlanabileceğini göstermektedir. Eğitim tek sefer yapılabilir ve sunum sırasında yalnızca Streamlit arayüzü çalıştırılarak demo yapılabilir. Böylece hem parametre verimli fine-tuning fikri hem de pratik bir Türkçe NLP uygulaması birlikte gösterilmiş olur.
