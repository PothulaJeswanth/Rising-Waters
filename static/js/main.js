// Rising Waters: Client-side Form Synchronization & Validation

document.addEventListener("DOMContentLoaded", () => {
    
    // Select all range sliders and numeric input boxes
    const sliders = document.querySelectorAll(".sync-slider");
    const numericInputs = document.querySelectorAll(".sync-input");

    // 1. Sync Slider changes to Numeric Inputs and Badges
    sliders.forEach(slider => {
        const targetBadgeId = slider.getAttribute("data-badge");
        const badgeSuffix = slider.getAttribute("data-suffix") || "";
        const badge = document.getElementById(targetBadgeId);
        
        // Find matching numeric entry
        const numericInput = document.getElementById(`${slider.id}_num`);
        
        slider.addEventListener("input", () => {
            let val = parseFloat(slider.value);
            
            // Format output for badge
            if (badge) {
                badge.textContent = `${val}${badgeSuffix}`;
            }
            
            // Set value in numeric field
            if (numericInput) {
                numericInput.value = val;
            }
        });
    });

    // 2. Sync Numeric Input changes back to Sliders and Badges
    numericInputs.forEach(input => {
        const sliderId = input.getAttribute("data-slider");
        const slider = document.getElementById(sliderId);
        
        input.addEventListener("change", () => {
            let val = parseFloat(input.value);
            const min = parseFloat(input.getAttribute("min"));
            const max = parseFloat(input.getAttribute("max"));

            // Validate constraints
            if (isNaN(val)) {
                val = parseFloat(slider.value);
                input.value = val;
            } else if (val < min) {
                val = min;
                input.value = min;
            } else if (val > max) {
                val = max;
                input.value = max;
            }

            // Sync slider
            if (slider) {
                slider.value = val;
                
                // Sync badge
                const targetBadgeId = slider.getAttribute("data-badge");
                const badgeSuffix = slider.getAttribute("data-suffix") || "";
                const badge = document.getElementById(targetBadgeId);
                if (badge) {
                    badge.textContent = `${val}${badgeSuffix}`;
                }
            }
        });
    });

    // 3. Initialize numeric inputs with slider default values
    sliders.forEach(slider => {
        const numericInput = document.getElementById(`${slider.id}_num`);
        if (numericInput) {
            numericInput.value = slider.value;
        }
    });

    // 4. Handle Simulation Spinner on Form Submit
    const form = document.getElementById("predictionForm");
    const submitBtn = document.getElementById("submitBtn");
    
    if (form && submitBtn) {
        const btnText = document.getElementById("btnText");
        const btnSpinner = document.getElementById("btnSpinner");
        
        form.addEventListener("submit", (e) => {
            // Disable button to prevent double submit
            submitBtn.setAttribute("disabled", "true");
            
            // Toggle spinner visuals
            if (btnText && btnSpinner) {
                btnText.classList.add("d-none");
                btnSpinner.classList.remove("d-none");
            }
        });
    }
});
