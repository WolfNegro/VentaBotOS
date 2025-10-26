// Gateway WhatsApp (Baileys) -> Webhook de VentaBotOS
const axios = require("axios");
const {
  makeWASocket,
  useMultiFileAuthState,
  fetchLatestBaileysVersion
} = require("@whiskeysockets/baileys");

const API_BASE = process.env.API_BASE || "http://127.0.0.1:7866";

async function start() {
  const { state, saveCreds } = await useMultiFileAuthState("./auth");
  const { version } = await fetchLatestBaileysVersion();

  const sock = makeWASocket({
    version,
    auth: state,
    printQRInTerminal: true, // QR en la consola
    browser: ["VentaBotOS", "Chrome", "1.0.0"]
  });

  sock.ev.on("creds.update", saveCreds);

  // Mensajes entrantes -> webhook /wa/incoming
  sock.ev.on("messages.upsert", async (m) => {
    const msg = m.messages && m.messages[0];
    if (!msg || msg.key.fromMe) return;

    // texto básico
    const text =
      msg.message?.conversation ||
      msg.message?.extendedTextMessage?.text ||
      msg.message?.ephemeralMessage?.message?.conversation ||
      "";

    const from = msg.key.remoteJid || "";
    try {
      await axios.post(`${API_BASE}/wa/incoming`, {
        from,
        to: "gateway",
        text,
        timestamp: new Date().toISOString(),
        direction: "in"
      }, { timeout: 5000 });
    } catch (e) {
      console.error("Webhook error:", e.message);
    }
  });

  console.log("Gateway listo. Esperando QR…");
}

start().catch(err => {
  console.error("Fatal:", err);
  process.exit(1);
});
