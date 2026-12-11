
async function verifyText() {

    const news = document.getElementById("newsText").value.trim();
    const resultDiv = document.getElementById("result");

    if (!news) {
        alert("Please enter news content.");
        return;
    }

    if (news.length < 20) {
        alert("Please enter at least 20 characters.");
        return;
    }

    resultDiv.replaceChildren();

    const loading = document.createElement("h3");
    loading.textContent = "Analysing news...";
    resultDiv.appendChild(loading);

    try {

        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text: news })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        resultDiv.replaceChildren();

        const card = document.createElement("div");
        card.className = "prediction-result";

        const heading = document.createElement("h2");
        heading.textContent = "Analysis Result";

        const prediction = document.createElement("h3");
        prediction.textContent = data.prediction;

        const outcomeClass = data.prediction
            .toLowerCase()
            .replace(/\s+/g, "-");

        prediction.className = "prediction-label " + outcomeClass;

        const scoreHeading = document.createElement("p");
        scoreHeading.textContent = "Model scores (not factual probabilities)";

        const fake = document.createElement("p");
        fake.textContent = "Fake-class score: " + data.fake_score + "%";

        const real = document.createElement("p");
        real.textContent = "Real-class score: " + data.real_score + "%";

        const barBackground = document.createElement("div");
        barBackground.className = "probability-track";

        const bar = document.createElement("div");
        bar.className = "probability-fill " + outcomeClass;

        bar.style.width = data.real_score + "%";
        barBackground.appendChild(bar);

        const explanation = document.createElement("p");
        explanation.textContent = data.explanation;

        const disclaimer = document.createElement("p");
        disclaimer.className = "prediction-disclaimer";
        disclaimer.textContent = data.disclaimer;

        card.append(
            heading,
            prediction,
            scoreHeading,
            fake,
            real,
            barBackground,
            explanation,
            disclaimer
        );

        resultDiv.appendChild(card);

    } catch (error) {

        resultDiv.replaceChildren();

        const errorMessage = document.createElement("p");
        errorMessage.textContent = error.message;

        resultDiv.appendChild(errorMessage);
    }
}
