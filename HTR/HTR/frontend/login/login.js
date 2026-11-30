document.getElementById("loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const email = document.getElementById("email").value;
    const password = document.getElementById("password").value;
    const errorMsg = document.getElementById("errorMsg");
    const submitBtn = document.querySelector(".btn-login");

    // Hide any previous error
    errorMsg.classList.remove("show");
    errorMsg.textContent = "";

    // Disable button briefly to prevent double submit
    submitBtn.disabled = true;
    submitBtn.innerHTML = `<span>Logging in</span> <i class="fas fa-spinner fa-spin"></i>`;

    try {
        const res = await fetch("/api/login", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            credentials: "include",
            body: JSON.stringify({ email, password })
        });
        const data = await res.json();
        if (res.ok) {
            if (data.role === "doctor") window.location.href = "/doctor-dashboard.html";
            else if (data.role === "pharmacist") window.location.href = "/pharmacist-dashboard.html";
            else if (data.role === "admin") window.location.href = "/admin-dashboard.html";
        } else {
            errorMsg.textContent = data.error || "Invalid credentials";
            errorMsg.classList.add("show");
        }
    } catch (err) {
        errorMsg.textContent = "Server error. Please try again later.";
        errorMsg.classList.add("show");
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = `<span>Login</span> <i class="fas fa-arrow-right"></i>`;
    }
});