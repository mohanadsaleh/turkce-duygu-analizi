from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from predict import FALLBACK_MESSAGE, ModelNotReadyError, get_model_status, predict_sentiment


st.set_page_config(
    page_title="BERTurk LoRA Duygu Analizi",
    layout="centered",
)

TURKISH_LABELS = {
    "negative": "negatif",
    "neutral": "nötr",
    "notr": "nötr",
    "positive": "pozitif",
}

EXAMPLE_SENTENCES = [
    "Bu ürün gerçekten çok güzel.",
    "Hizmetten hiç memnun kalmadım.",
    "Film ortalama seviyedeydi.",
]


def show_model_status() -> dict[str, str]:
    status = get_model_status()

    if status["state"] == "missing":
        st.warning(status["message"])
    elif status["state"] == "fallback":
        st.info(FALLBACK_MESSAGE)
    else:
        st.success(status["message"])

    return status


def sentiment_page() -> None:
    st.title("Türkçe Duygu Analizi")
    status = show_model_status()

    if "input_text" not in st.session_state:
        st.session_state.input_text = ""

    st.write("Hazır örnekler:")
    for sentence in EXAMPLE_SENTENCES:
        if st.button(sentence, use_container_width=True):
            st.session_state.input_text = sentence

    text = st.text_area(
        "Türkçe cümle",
        key="input_text",
        height=120,
        placeholder="Örn: Bu ürün gerçekten çok güzel.",
    )

    if st.button("Analiz Et", type="primary", use_container_width=True):
        if status["state"] == "missing":
            st.warning("Önce train_lora.py dosyasını çalıştırmanız gerekiyor.")
            return

        try:
            result = predict_sentiment(text)
        except ModelNotReadyError as exc:
            st.warning(str(exc))
            return
        except ValueError as exc:
            st.warning(str(exc))
            return
        except Exception as exc:
            st.error(f"Tahmin sırasında hata oluştu: {exc}")
            return

        predicted_label = TURKISH_LABELS.get(result["predicted_label"], result["predicted_label"])
        confidence_percent = result["confidence"] * 100

        st.subheader("Tahmin Sonucu")
        st.metric("Duygu", predicted_label)
        st.metric("Confidence score", f"{confidence_percent:.2f}%")

        if result.get("model_mode") == "fallback":
            st.info(FALLBACK_MESSAGE)


def efficiency_page() -> None:
    st.title("PEFT / LoRA Verimlilik Analizi")

    comparison = pd.DataFrame(
        [
            {
                "Yöntem": "Full Fine-Tuning",
                "Ne eğitilir?": "BERTurk modelinin tüm ağırlıkları",
                "Eğitilebilir parametre miktarı": "Çok yüksek, yaklaşık tüm model",
                "Bellek kullanımı": "Yüksek",
                "Zorluk": "Orta",
                "Hangi durumda uygundur?": "Güçlü donanım ve büyük veri olduğunda",
            },
            {
                "Yöntem": "LoRA",
                "Ne eğitilir?": "Küçük adapter matrisleri ve sınıflandırıcı katmanı",
                "Eğitilebilir parametre miktarı": "Düşük",
                "Bellek kullanımı": "Daha düşük",
                "Zorluk": "Daha kolay",
                "Hangi durumda uygundur?": "Yerel ve sınırlı donanımlı eğitimlerde",
            },
            {
                "Yöntem": "QLoRA",
                "Ne eğitilir?": "4-bit nicemlenmiş model üzerinde LoRA adapterleri",
                "Eğitilebilir parametre miktarı": "Düşük",
                "Bellek kullanımı": "Çok düşük",
                "Zorluk": "Daha teknik",
                "Hangi durumda uygundur?": "Çok büyük modellerde bellek tasarrufu gerektiğinde",
            },
        ]
    )
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    methods = ["Full Fine-Tuning", "LoRA"]
    trainable_params = [110_000_000, 300_000]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(methods, trainable_params, color=["#3d5a80", "#ee6c4d"])
    ax.set_ylabel("Eğitilebilir parametre sayısı")
    ax.set_title("Eğitilebilir Parametre Karşılaştırması")
    ax.bar_label(bars, labels=["~110M", "~300K"])
    ax.set_yscale("log")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    st.pyplot(fig)

    st.caption(
        "Grafik, BERT-base ölçeği ve bu projedeki LoRA ayarları için yaklaşık farkı gösterir. "
        "QLoRA bu projede eğitilmemiştir; yalnızca teorik karşılaştırmada yer alır."
    )


def main() -> None:
    page = st.sidebar.radio(
        "Sayfa",
        ["Türkçe Duygu Analizi", "PEFT / LoRA Verimlilik Analizi"],
    )

    if page == "Türkçe Duygu Analizi":
        sentiment_page()
    else:
        efficiency_page()


if __name__ == "__main__":
    main()
