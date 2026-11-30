function signup() {
    const users = JSON.parse(localStorage.getItem("users") || "[]");

    const user = {
        name: document.getElementById("name").value,
        email: document.getElementById("email").value,
        password: document.getElementById("password").value,
        role: document.getElementById("role").value
    };

    users.push(user);
    localStorage.setItem("users", JSON.stringify(users));

    alert("Account created!");
    window.location.href = "index.html";
}

function login() {
    const users = JSON.parse(localStorage.getItem("users") || "[]");

    const email = document.getElementById("email").value;
    const pass = document.getElementById("password").value;
    const role = document.getElementById("role").value;

    const user = users.find(u => u.email === email && u.password === pass && u.role === role);

    if (!user) return alert("Invalid credentials!");

    localStorage.setItem("activeUser", JSON.stringify(user));

    // redirect based on role
    if (role === "doctor") window.location.href = "dashboards/doctor.html";
    if (role === "pharmacist") window.location.href = "dashboards/pharmacist.html";
    if (role === "admin") window.location.href = "dashboards/admin.html";
}

function logout() {
    localStorage.removeItem("activeUser");
    window.location.href = "../index.html";
}
