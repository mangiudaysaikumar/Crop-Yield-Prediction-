const sliders = document.querySelectorAll('.custom-range');
sliders.forEach(slider => {
    const updateTrack = () => {
        const val = (slider.value - slider.min) / (slider.max - slider.min) * 100;
        slider.nextElementSibling.style.setProperty('--track-fill', `${val}%`);
        const targetId = slider.id;
        let spanId = "";
        if(targetId === "historical_yield") spanId = "hist_val";
        if(targetId === "fertilizer") spanId = "fert_val";
        if(targetId === "soil_ph") spanId = "ph_val";
        if(targetId === "solar_radiation") spanId = "rad_val";
        if(targetId === "precipitation") spanId = "precip_val";
        if(spanId) {
            document.getElementById(spanId).innerText = slider.value;
        }
    };
    slider.addEventListener('input', updateTrack);
    updateTrack();
});
const form = document.getElementById('predictionForm');
const submitBtn = document.getElementById('submitBtn');
const loadingState = document.getElementById('loading');
const resultsContainer = document.getElementById('results');
const emptyState = document.getElementById('empty-state');
const predictedValueDOM = document.getElementById('predicted_value');
const predictedValueTAcreDOM = document.getElementById('predicted_value_t_acre');
const predictedValueQAcreDOM = document.getElementById('predicted_value_q_acre');
const accuracyValueDOM = document.getElementById('accuracy_value');
let polarChart, lineChart, doughnutChart;
form.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
        emptyState.classList.add('hidden');
        resultsContainer.classList.add('hidden');
        loadingState.classList.remove('hidden');
        submitBtn.disabled = true;
        submitBtn.innerText = 'Analyzing...';
        const payload = {
            crop_type: parseInt(document.getElementById('crop_type').value),
            historical_yield: parseFloat(document.getElementById('historical_yield').value),
            fertilizer: parseFloat(document.getElementById('fertilizer').value),
            soil_ph: parseFloat(document.getElementById('soil_ph').value),
            solar_radiation: parseFloat(document.getElementById('solar_radiation').value),
            precipitation: parseFloat(document.getElementById('precipitation').value)
        };
        await new Promise(r => setTimeout(r, 600));
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        if(!response.ok) {
            const rawText = await response.text();
            throw new Error(`API Error: ${response.status} - ${rawText}`);
        }
        const data = await response.json();
        loadingState.classList.add('hidden');
        resultsContainer.classList.remove('hidden');
        const yield_t_ha = data.predicted_yield_t_ha;
        const yield_t_acre = (yield_t_ha / 2.47105).toFixed(2);
        const yield_q_acre = ((yield_t_ha / 2.47105) * 10).toFixed(2);
        if (predictedValueDOM) animateCountUp(predictedValueDOM, yield_t_ha);
        if (predictedValueTAcreDOM) animateCountUp(predictedValueTAcreDOM, yield_t_acre);
        if (predictedValueQAcreDOM) animateCountUp(predictedValueQAcreDOM, yield_q_acre);
        if (accuracyValueDOM) animateCountUp(accuracyValueDOM, data.accuracy);
        try {
            renderCharts(data.feature_impacts, data.temporal_series, data.historical_yield, data.predicted_yield_t_ha, data.modality_influence);
        } catch(chartErr) {
            console.error("Non-fatal Chart Rendering Error:", chartErr);
        }
    } catch (error) {
        console.error("Prediction Error:", error);
        alert("An error occurred analyzing the data. Check the browser console. " + error.message);
        loadingState.classList.add('hidden');
        emptyState.classList.remove('hidden');
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerText = 'Predict Crop Yield';
    }
});
function animateCountUp(element, finalValue, duration=1500) {
    let startTimestamp = null;
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp;
        const progress = Math.min((timestamp - startTimestamp) / duration, 1);
        const ease = 1 - Math.pow(1 - progress, 4);
        const animatedVal = (ease * parseFloat(finalValue)).toFixed(1);
        element.innerHTML = animatedVal;
        if (progress < 1) {
            window.requestAnimationFrame(step);
        }
    };
    window.requestAnimationFrame(step);
}
Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.color = '#64748b';
function renderCharts(featureImpacts, temporalArray, histYield, predYield, modalityInfluence) {
    const featureLabels = Object.keys(featureImpacts);
    const featureData = Object.values(featureImpacts);
    if (polarChart) {
        polarChart.data.labels = featureLabels;
        polarChart.data.datasets[0].data = featureData;
        polarChart.update();
    } else {
        const ctxPolar = document.getElementById('featureChart').getContext('2d');
        polarChart = new Chart(ctxPolar, {
            type: 'polarArea',
            data: {
                labels: featureLabels,
                datasets: [{
                    data: featureData,
                    backgroundColor: [
                        'rgba(16, 185, 129, 0.8)',
                        'rgba(59, 130, 246, 0.8)',
                        'rgba(139, 92, 246, 0.8)',
                        'rgba(245, 158, 11, 0.8)'
                    ],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { r: { ticks: { display: false }, grid: { color: 'rgba(0,0,0,0.05)' } } },
                plugins: { legend: { position: 'right', labels: { usePointStyle: true, boxWidth: 8 } } }
            }
        });
    }
    if (lineChart) {
        lineChart.data.datasets[0].data = temporalArray;
        lineChart.update();
    } else {
        const ctxLine = document.getElementById('temporalChart').getContext('2d');
        let gradientLine = ctxLine.createLinearGradient(0, 0, 0, 300);
        gradientLine.addColorStop(0, 'rgba(16, 185, 129, 0.2)');
        gradientLine.addColorStop(1, 'rgba(16, 185, 129, 0)');
        lineChart = new Chart(ctxLine, {
            type: 'line',
            data: {
                labels: Array.from({length: 52}, (_, i) => `W${i+1}`),
                datasets: [{
                    label: 'Weather Impact',
                    data: temporalArray,
                    borderColor: '#10b981',
                    backgroundColor: gradientLine,
                    borderWidth: 2,
                    tension: 0.4,
                    fill: true,
                    pointRadius: 0,
                    pointHoverRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { 
                    x: { display: false },
                    y: { display: false, min: -3, max: 3 } 
                },
                plugins: { legend: { display: false } },
                interaction: { mode: 'index', intersect: false }
            }
        });
    }
    const infLabels = Object.keys(modalityInfluence);
    const infData = Object.values(modalityInfluence);
    if (doughnutChart) {
        doughnutChart.data.labels = infLabels;
        doughnutChart.data.datasets[0].data = infData;
        doughnutChart.update();
    } else {
        const ctxDoughnut = document.getElementById('influenceChart').getContext('2d');
        doughnutChart = new Chart(ctxDoughnut, {
            type: 'doughnut',
            data: {
                labels: infLabels,
                datasets: [{
                    data: infData,
                    backgroundColor: ['#10b981', '#3b82f6', '#8b5cf6'],
                    borderWidth: 0,
                    hoverOffset: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '80%',
                plugins: { legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 8 } } }
            }
        });
    }
}