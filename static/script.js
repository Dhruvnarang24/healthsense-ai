const chatBox = document.getElementById("chat");
const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const button = form.querySelector("button");

function addMessage(text, who, sources) {
  const wrap = document.createElement("div");
  wrap.className = "msg " + who;

  const p = document.createElement("p");
  p.textContent = text;
  wrap.appendChild(p);

  if (sources && sources.length) {
    const line = document.createElement("div");
    line.className = "sources";
    line.textContent = "Sources: " + sources.map(function (s) { return s.title; }).join(", ");
    wrap.appendChild(line);
  }

  chatBox.appendChild(wrap);
  wrap.scrollIntoView({ behavior: "smooth", block: "end" });
  return wrap;
}

form.addEventListener("submit", async function (event) {
  event.preventDefault();
  const message = input.value.trim();
  if (!message) return;

  addMessage(message, "user");
  input.value = "";
  button.disabled = true;
  const waiting = addMessage("Checking my notes...", "bot");

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: message })
    });
    const data = await res.json();
    waiting.remove();
    if (data.error) {
      addMessage(data.error, "bot");
    } else {
      addMessage(data.answer, "bot", data.sources);
    }
  } catch (err) {
    waiting.remove();
    addMessage("Something went wrong. Please try again.", "bot");
  } finally {
    button.disabled = false;
    input.focus();
  }
});
