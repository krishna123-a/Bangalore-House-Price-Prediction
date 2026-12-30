const form = document.getElementById("prediction-form");

const locationSelect = document.getElementById("location");
const predictButton = document.getElementById("predict-button");

const loading = document.getElementById("loading");
const result = document.getElementById("result");
const predictedPrice = document.getElementById("predicted-price");
const resultDetails = document.getElementById("result-details");
const errorMessage = document.getElementById("error-message");


// STEP 1: Load locations from FastAPI
async function loadLocations() {
    try {
        const response = await fetch("/api/locations");

        if (!response.ok) {
            throw new Error("Unable to load locations");
        }

        const data = await response.json();

        locationSelect.innerHTML =
            '<option value="">Select Location</option>';

        data.locations.forEach(location => {
            const option = document.createElement("option");
            option.value = location;
            option.textContent = location;
            locationSelect.appendChild(option);
        });

    } catch (error) {
        locationSelect.innerHTML =
            '<option value="">Locations unavailable</option>';
        showError(error.message);
    }
}


// STEP 2: Display error
function showError(message) {
    errorMessage.textContent = message;
    errorMessage.classList.remove("hidden");
}


// STEP 3: Clear previous messages
function clearMessages() {
    result.classList.add("hidden");
    errorMessage.classList.add("hidden");
}


// STEP 4: Handle prediction form
form.addEventListener("submit", async function(event) {

    event.preventDefault();
    clearMessages();

    const location = locationSelect.value;
    const bhk = Number(document.getElementById("bhk").value);
    const bath = Number(document.getElementById("bath").value);
    const sqft = Number(
        document.getElementById("total_sqft_num").value
    );

    // Validate input
    if (!location || !Number.isInteger(bhk) ||
        !Number.isInteger(bath) ||
        bhk <= 0 || bath <= 0 || sqft <= 0 ||
        !Number.isFinite(sqft)) {

        showError("Please enter valid house details.");
        return;
    }

    predictButton.disabled = true;
    predictButton.textContent = "Predicting...";
    loading.classList.remove("hidden");

    try {

        // Send request to FastAPI
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                location: location,
                bhk: bhk,
                bath: bath,
                total_sqft_num: sqft
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        // IMPORTANT:
        // This conversion assumes model output is in Lakhs.
        const priceInRupees = data.predicted_price * 100000;

        // Format Indian currency
        const formattedPrice = new Intl.NumberFormat("en-IN", {
            style: "currency",
            currency: "INR",
            maximumFractionDigits: 0
        }).format(priceInRupees);

        // Display result
        predictedPrice.textContent = formattedPrice;

        resultDetails.textContent =
            `${data.model} | ${data.location} | ${data.bhk} BHK | ` +
            `${data.bathrooms} Bathrooms | ${data.total_sqft} sqft`;

        result.classList.remove("hidden");

        result.scrollIntoView({
            behavior: "smooth",
            block: "nearest"
        });

    } catch (error) {
        showError(error.message);

    } finally {
        loading.classList.add("hidden");
        predictButton.disabled = false;
        predictButton.textContent = "Predict Price";
    }
});


// STEP 5: Load locations when website opens
loadLocations();
