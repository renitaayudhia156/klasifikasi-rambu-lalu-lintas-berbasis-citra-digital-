const $ = id => document.getElementById(id);
const ctx = $("kanvas").getContext("2d");
let gambar = null;

function halaman() {
  const id = location.hash.slice(1) || "periksa";
  document.querySelectorAll("section").forEach(s => s.classList.toggle("aktif", s.id === id));
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("aktif", a.hash === "#" + id));
  scrollTo(0, 0);
}
addEventListener("hashchange", halaman); halaman();

function gambarUlang() {
  if (!gambar) return;
  const s = Math.min(gambar.width, gambar.height) / $("zum").value;
  ctx.drawImage(gambar, (gambar.width - s) / 2, (gambar.height - s) / 2, s, s, 0, 0, 288, 288);
}
function pakai(file) {
  if (!file) return;
  const img = new Image();
  img.onload = () => { gambar = img; $("zum").value = 1; gambarUlang(); $("kirim").disabled = false; $("hasil").innerHTML = ""; $("pesan").textContent = ""; };
  img.onerror = () => $("pesan").textContent = "Gambar tidak bisa dibuka. Pilih JPG atau PNG.";
  img.src = URL.createObjectURL(file);
}
["berkas", "kamera"].forEach(i => $(i).onchange = e => pakai(e.target.files[0]));
const zona = $("jatuh");
zona.ondragover = e => { e.preventDefault(); zona.classList.add("seret"); };
zona.ondragleave = () => zona.classList.remove("seret");
zona.ondrop = e => { e.preventDefault(); zona.classList.remove("seret"); pakai(e.dataTransfer.files[0]); };
$("zum").oninput = gambarUlang;
$("batas").oninput = e => $("nilaiBatas").textContent = e.target.value + "%";

const persen = v => (v * 100).toFixed(1) + "%";
$("kirim").onclick = () => $("kanvas").toBlob(async blob => {
  const data = new FormData();
  data.append("gambar", blob, "rambu.png");
  $("kirim").disabled = true; $("pesan").textContent = "Sedang memeriksa...";
  try {
    const r = await fetch("/periksa", { method: "POST", body: data });
    const j = await r.json();
    if (!r.ok) throw new Error(j.galat);
    const batas = $("batas").value / 100;
    $("hasil").innerHTML = j.hasil.map(h => `<article><h2>${h.model}</h2>
      <h3>${h.top[0].nama}</h3>${h.top[0].nilai < batas ? '<p class="ragu">Keyakinan rendah. Coba foto yang lebih jelas.</p>' : ""}
      ${h.peta ? `<img src="${h.peta}" alt="Peta Grad-CAM ${h.model}"><a href="${h.peta}" download="gradcam_${h.model}.png">Unduh peta</a>` : "<p>Rata-rata probabilitas CNN dan MobileNetV2.</p>"}
      ${h.top.map(t => `<div>${t.nama}: ${persen(t.nilai)}<meter value="${t.nilai}"></meter></div>`).join("")}</article>`).join("");
    const [a, b] = j.hasil.map(h => h.top[0].nama);
    $("pesan").textContent = a === b ? "Kedua model sepakat: " + a : "Kedua model berbeda pendapat. Periksa peta Grad-CAM.";
    simpan({ foto: $("kanvas").toDataURL("image/jpeg", 0.5), teks: `CNN: ${a}, MobileNetV2: ${b}`, waktu: new Date().toLocaleString("id-ID") });
  } catch (e) { $("pesan").textContent = e.message || "Server tidak menjawab."; }
  $("kirim").disabled = false;
});

function baca() { try { return JSON.parse(localStorage.getItem("riwayat")) || []; } catch { return []; } }
function tampil(d) {
  $("riwayat").innerHTML = d.length ? d.map(x => `<li><img src="${x.foto}" width="56" alt=""><span>${x.teks}<br><small>${x.waktu}</small></span></li>`).join("") : "<li>Belum ada riwayat.</li>";
}
function simpan(item) {
  const d = [item, ...baca()].slice(0, 6);
  try { localStorage.setItem("riwayat", JSON.stringify(d)); } catch {}
  tampil(d);
}
$("hapus").onclick = () => { localStorage.removeItem("riwayat"); tampil([]); };
tampil(baca());
$("cari").oninput = e => document.querySelectorAll("ol li").forEach((li, i) => {
  li.value = i; li.hidden = !li.textContent.toLowerCase().includes(e.target.value.toLowerCase());
});
const KOLOM = ["CNN", "MobileNetV2", "Gabungan"];
let csv = "";
const teks = h => `${h.nama} (${(h.nilai * 100).toFixed(1)}%)`;

function isiTabel(tabel, judul, baris) {
  tabel.innerHTML = "";
  [[judul, ...KOLOM], ...baris].forEach((b, i) => {
    const tr = tabel.insertRow();
    b.forEach(v => {
      const sel = tr.appendChild(document.createElement(i ? "td" : "th"));
      sel.append(v);
    });
  });
}

async function kirim(url, files) {
  const data = new FormData();
  [...files].forEach(f => data.append("gambar", f));
  $("info").textContent = "Sedang memeriksa...";
  try {
    const r = await fetch(url, { method: "POST", body: data });
    const j = await r.json();
    if (!r.ok) throw new Error(j.galat);
    $("info").textContent = "Selesai.";
    return j.hasil;
  } catch (e) {
    $("info").textContent = "Gagal: " + e.message + " (total ukuran maksimal 32 MB)";
  }
}

$("banyak").onchange = async e => {
  const hasil = await kirim("/banyak", e.target.files);
  if (!hasil) return;
  const baris = hasil.map(h => [h.berkas, ...KOLOM.map(k => teks(h[k]))]);
  isiTabel($("tabelBanyak"), "Berkas", baris);
  const aman = v => '"' + v.replace(/^[=+\-@]/, "'$&").replace(/"/g, '""') + '"';
  csv = [["Berkas", ...KOLOM], ...baris].map(b => b.map(aman).join(",")).join("\n");
  $("unduh").hidden = false;
};

$("unduh").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "hasil_pemeriksaan.csv";
  a.click();
};

$("tahan").onchange = async e => {
  const hasil = await kirim("/tahan", e.target.files);
  if (!hasil) return;
  isiTabel($("tabelTahan"), "Kondisi", hasil.map(h => {
    const sel = document.createElement("div");
    const img = new Image(80, 80);
    img.src = h.foto; img.alt = h.kondisi;
    sel.append(img, document.createElement("br"), h.kondisi);
    return [sel, ...KOLOM.map(k => teks(h[k]))];
  }));
};
