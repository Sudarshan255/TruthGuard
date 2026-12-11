
const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: {
            labels: {
                color: "#ffffff"
            }
        }
    },
    scales: {
        x: {
            ticks: { color: "#aab4ca" },
            grid: { color: "#283553" }
        },
        y: {
            ticks: { color: "#aab4ca" },
            grid: { color: "#283553" },
            beginAtZero: true
        }
    }
};

new Chart(document.getElementById("verificationChart"), {
    type: "line",
    data: {
        labels: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        datasets: [{
            label: "Sample Analyses",
            data: [12, 19, 15, 25, 30, 22, 35],
            borderColor: "#9295ff",
            backgroundColor: "rgba(146,149,255,0.15)",
            fill: true,
            tension: 0.4
        }]
    },
    options: chartOptions
});

new Chart(document.getElementById("classificationChart"), {
    type: "doughnut",
    data: {
        labels: ["Potentially Fake", "Likely Genuine", "Needs Verification"],
        datasets: [{
            data: [420, 680, 150],
            backgroundColor: ["#fb7185", "#4ade80", "#fbbf24"],
            borderWidth: 0
        }]
    },
    options: {
        responsive: true,
        plugins: {
            legend: {
                position: "bottom",
                labels: { color: "#ffffff" }
            }
        }
    }
});
