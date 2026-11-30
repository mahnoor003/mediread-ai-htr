document.getElementById("loginForm").addEventListener("submit", function(e) {
    e.preventDefault();

    const email = document.getElementById("email").value.trim();
    const pass = document.getElementById("password").value.trim();
    const errorMsg = document.getElementById("errorMsg");

    // Fake database for demonstration
    const users = JSON.parse(localStorage.getItem("mediread_users")) || [];

    
    const user = users.find(
        u => u.email === email && u.password === pass
    );

    if (!user) {
        errorMsg.textContent = "Invalid email or password!";
        return;
    }

    // Store logged user
    localStorage.setItem("mediread_logged_in", JSON.stringify(user));

    // Route based on role
    if (user.role === "doctor") window.location.href = "doctor-dashboard.html";
    if (user.role === "admin") window.location.href = "admin-dashboard.html";
    if (user.role === "pharmacist") window.location.href = "pharmacist-dashboard.html";
});


document.getElementById("loginBtn").addEventListener("click", function() {
    const role = document.getElementById("roleSelect").value;

    if (role === "doctor") {
        window.location.href = "doctor.html";
    }
    else if (role === "pharmacist") {
        window.location.href = "pharmacist.html";
    }
    else if (role === "admin") {
        window.location.href = "admin-dashboard.html";
    }
});
