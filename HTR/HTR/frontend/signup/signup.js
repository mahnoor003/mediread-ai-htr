document.getElementById("signupForm").addEventListener("submit", async (e) => {
    e.preventDefault();

    const name = document.getElementById("name").value.trim();
    const email = document.getElementById("email").value.trim();
    const password = document.getElementById("password").value;
    const role = document.getElementById("role").value;
    const errorMsg = document.getElementById("errorMsg");
    const successMsg = document.getElementById("successMsg");
    const submitBtn = document.querySelector(".btn-signup");

    // Reset messages
    errorMsg.classList.remove("show");
    successMsg.classList.remove("show");
    errorMsg.textContent = "";
    successMsg.textContent = "";

    if (!role) {
        errorMsg.textContent = "Please select a role.";
        errorMsg.classList.add("show");
        return;
    }

    // Disable button and show loading
    submitBtn.disabled = true;
    submitBtn.innerHTML = `<span>Creating account</span> <i class="fas fa-spinner fa-spin"></i>`;

    try {
        const res = await fetch("/api/signup", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name, email, password, role })
        });
        const data = await res.json();
        if (res.ok) {
            successMsg.textContent = "Account created! Redirecting to login...";
            successMsg.classList.add("show");
            setTimeout(() => window.location.href = "/login/login.html", 1500);
        } else {
            errorMsg.textContent = data.error || "Signup failed. Please try again.";
            errorMsg.classList.add("show");
        }
    } catch (err) {
        errorMsg.textContent = "Server error. Please try again later.";
        errorMsg.classList.add("show");
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = `<span>Create Account</span> <i class="fas fa-arrow-right"></i>`;
    }
});