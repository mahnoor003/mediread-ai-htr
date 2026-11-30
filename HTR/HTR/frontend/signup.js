document.getElementById("signupForm").addEventListener("submit", function(e) {
    e.preventDefault();

    const name = document.getElementById("name").value.trim();
    const email = document.getElementById("email").value.trim();
    const pass = document.getElementById("password").value.trim();
    const role = document.getElementById("role").value;

    const errorMsg = document.getElementById("errorMsg");
    const successMsg = document.getElementById("successMsg");

    errorMsg.textContent = "";
    successMsg.textContent = "";

    if (!role) {
        errorMsg.textContent = "Please select a role.";
        return;
    }

    let users = JSON.parse(localStorage.getItem("mediread_users")) || [];

    if (users.some(u => u.email === email)) {
        errorMsg.textContent = "Email already registered!";
        return;
    }

    const userObj = {
        name,
        email,
        password: pass,
        role
    };

    users.push(userObj);
    localStorage.setItem("mediread_users", JSON.stringify(users));

    successMsg.textContent = "Account created successfully!";
    
    setTimeout(() => {
        window.location.href = "login.html";
    }, 1200);
});
