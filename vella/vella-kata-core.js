/* Vella kelas kata - inference transformer murni di JS (browser/Node).
 *
 * Jawaban SELALU dihasilkan transformer yang dilatih (bobot di
 * vella-kata-model.js). Tidak ada if-else jawaban, tidak ada pencarian
 * jawaban kalengan, tidak ada aturan penolakan buatan.
 * Yang ada di sini hanya:
 *  - tokenizer: huruf kecil, buang tanda baca/emoji, angka jadi kata,
 *    singkatan chat umum (km->kamu, udh->sudah, ...), kata memanjang
 *    (halooo->halo), kata tak dikenal -> <takkenal> (model dilatih
 *    menjawab belum tahu untuk token itu),
 *  - decoder transformer dengan KV-cache (satu posisi per token,
 *    jadi HP lemah tetap lancar),
 *  - token khusus selain <selesai> dilarang muncul di keluaran.
 *
 * Pakai:
 *   const vella = VellaKata.buat(VELLA_KATA_MODEL);
 *   vella.jawab("halo vella kamu senang tidak?")        // greedy
 *   vella.jawab("halo", { suhu: 0.6 })                  // sedikit variasi
 */
(function (akar) {
  "use strict";

  var ALIAS = {
    km: "kamu", kmu: "kamu", aq: "aku", ak: "aku", gk: "gak", ngk: "nggak",
    tdk: "tidak", tak: "tidak", udh: "sudah", udah: "sudah", blm: "belum",
    bgt: "banget", yg: "yang", dgn: "dengan", krn: "karena", karna: "karena",
    gmn: "gimana", knp: "kenapa", syg: "sayang", lg: "lagi", skrg: "sekarang",
    trus: "terus", jgn: "jangan", tp: "tapi", dek: "adik", bunda: "mami",
    mamih: "mami", papih: "papah", cape: "capek", laper: "lapar",
    seneng: "senang", pinter: "pintar", bener: "benar", bobok: "bobo",
    ceritain: "ceritakan", dmn: "dimana", kpn: "kapan", sapa: "siapa",
    gimna: "gimana", ngapain: "ngapain", pengen: "pengen", pingin: "pengen",
    kepengen: "pengen", gitu: "begitu", gini: "begini", aja: "saja",
    doang: "saja", kok: "kok", sih: "sih", deh: "dong", yuk: "yuk",
    ayok: "ayo", ayo: "ayo", makasih: "makasih", trimakasih: "terima",
    kaka: "kakak", kk: "kakak", adek: "adik", cpt: "cepat", bsk: "besok",
    kmrn: "kemarin", td: "tadi", nnti: "nanti", sm: "sama", ama: "sama",
    buat: "buat", bwt: "buat", dr: "dari", ke: "ke", di: "di",
    bangun: "bangun", ngantuk: "ngantuk", kantuk: "ngantuk",
    mengantuk: "mengantuk", hehehe: "hehe", haha: "hehe", wkwk: "hehe",
    wah: "wah", weh: "eh", hey: "hei", haii: "hai", halow: "halo",
    // kelas 2: singkatan/typo/slang chat sehari-hari -> kata yang dia kenal
    ywd: "yaudah", ywdh: "yaudah", yauda: "yaudah", ydh: "yaudah",
    lo: "lu", elo: "lu", gua: "gue", gw: "gue", gwe: "gue",
    kid: "kids", bocil: "cil", braw: "bro", brow: "bro",
    gaes: "guys", gais: "guys", damn: "wah", anjay: "wah",
    wkwkwk: "hehe", wkwkwkwk: "hehe", hahaha: "hehe", xixi: "hehe",
    lol: "hehe", mantul: "mantap", mntap: "mantap", kren: "keren",
    jlek: "jelek", cntik: "cantik", gnteng: "ganteng", lcu: "lucu",
    snyal: "sinyal", kwota: "kuota", quota: "kuota", lmot: "lemot",
    batre: "baterai", batrai: "baterai", casan: "cas", charger: "cas",
    hape: "hp", handphone: "hp", ponsel: "hp",
    donlot: "unduh", donlod: "download", aplod: "upload", uplod: "upload",
    simpen: "simpan", nyimpen: "simpan", simpanin: "simpan",
    hpus: "hapus", krim: "kirim", kirimin: "kirim", bntr: "bentar",
    sbntar: "sebentar", gaskeun: "gas", gasken: "gas", sip: "siap",
    kelar: "selesai", done: "selesai", papji: "pubg", pabji: "pubg",
    rebah: "rebahan", cpek: "capek", lpr: "lapar", ngntuk: "ngantuk",
    psing: "pusing", males: "malas", mls: "malas", bngung: "bingung",
    gmpang: "gampang", srius: "serius", bneran: "beneran",
    becanda: "bercanda", canda: "bercanda", boong: "bohong",
    trserah: "terserah", santuy: "santai", chill: "santai",
    mslah: "masalah", ngbut: "ngebut", vela: "vella", fella: "vella",
    pah: "papah", iye: "iya", yoi: "iya", kagak: "gak", kaga: "gak",
    ndak: "gak", belom: "belum", blom: "belum", skrng: "sekarang",
    nnt: "nanti", bsok: "besok", kmarin: "kemarin", kemaren: "kemarin",
    gmna: "gimana", knpa: "kenapa", apaan: "apa", brp: "berapa",
    brapa: "berapa", mna: "mana", soalnya: "karena", tpi: "tapi",
    trs: "terus", abis: "habis", jngan: "jangan", blh: "boleh",
    bole: "boleh", mw: "mau", mo: "mau", pngen: "pengen", pgn: "pengen",
    syang: "sayang", kngen: "kangen", mkn: "makan", tdr: "tidur",
    bljr: "belajar", krja: "kerja", skolah: "sekolah", rmh: "rumah",
    kmpung: "kampung", ujan: "hujan", duit: "uang", cuan: "uang",
    leptop: "laptop", web: "website", situs: "website",
    onlen: "online", oflen: "offline", inet: "internet", wipi: "wifi",
    poto: "foto", fhoto: "foto", vidio: "video", pidio: "video",
    music: "musik", cet: "chat", chatting: "chat", apk: "aplikasi",
    app: "aplikasi", gem: "game", games: "game", sambel: "sambal",
    hrg: "harga", grtis: "gratis", orderan: "pesanan", order: "pesanan",
    coding: "ngoding", english: "inggris", sori: "sorry", plis: "please",
    ngerti: "mengerti", maen: "main", bngt: "banget", skali: "sekali",
    emng: "emang", jual: "jualan", bener2: "beneran"
  };
  var ANGKA = ["nol","satu","dua","tiga","empat","lima","enam","tujuh",
               "delapan","sembilan","sepuluh"];

  function b64keInt8(s) {
    if (s instanceof Int8Array) return s; // dari blob biner terenkripsi
    var bin;
    if (typeof Buffer !== "undefined") {
      var b = Buffer.from(s, "base64");
      return new Int8Array(b.buffer, b.byteOffset, b.length);
    }
    bin = atob(s);
    var out = new Int8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = (bin.charCodeAt(i) << 24) >> 24;
    return out;
  }

  function buat(model) {
    var d = model.d, L = model.layers, H = model.heads, ff = model.ff,
        ctx = model.ctx, vocab = model.vocab, dh = d / H;
    var id = {};
    vocab.forEach(function (w, i) { id[w] = i; });

    // dekuantisasi sekali saat muat: int8 per baris -> Float32Array
    var T = {};
    Object.keys(model.tensors).forEach(function (nama) {
      var t = model.tensors[nama];
      if (t.f) { T[nama] = Float32Array.from(t.f); return; }
      var q = b64keInt8(t.q), kolom = t.s[1], out = new Float32Array(q.length);
      for (var r = 0; r < t.s[0]; r++) {
        var skala = t.sc[r], awal = r * kolom;
        for (var c = 0; c < kolom; c++) out[awal + c] = q[awal + c] * skala;
      }
      T[nama] = out;
    });

    function kataKeId(w) {
      if (/^\d+$/.test(w)) {
        var n = parseInt(w, 10);
        return n <= 10 ? id[ANGKA[n]] : id["<takkenal>"];
      }
      if (ALIAS[w] && id[ALIAS[w]] !== undefined) w = ALIAS[w];
      if (id[w] !== undefined) return id[w];
      var pangkal = w.replace(/(nya|ku|mu|lah|kah|deh)$/, "");
      var coba = [
        w.replace(/(.)\1+/g, "$1"),                       // halooo -> halo
        pangkal,                                           // bukunya -> buku
        pangkal.replace(/(.)\1+/g, "$1"),
        pangkal.replace(/(in|kan|an)$/, ""),               // simpanin -> simpan
        pangkal.replace(/^(di|ke|se)/, ""),                // disimpan -> simpan
        pangkal.replace(/^(di|ke|se)/, "").replace(/(in|kan|an)$/, ""),
        pangkal.replace(/^nge/, ""), pangkal.replace(/^me/, "")
      ];
      for (var i = 0; i < coba.length; i++) {
        var c = ALIAS[coba[i]] || coba[i];
        if (id[c] !== undefined) return id[c];
      }
      return id["<takkenal>"];
    }

    function tokenize(teks) {
      return String(teks || "").toLowerCase()
        .replace(/([\p{L}]+)2(?![\p{L}\p{N}])/gu, "$1 $1")
        .replace(/[^\p{L}\p{N}\s]/gu, " ")
        .split(/\s+/).filter(Boolean).map(kataKeId);
    }

    function ln(x, g, b, out) {
      var mu = 0, i;
      for (i = 0; i < d; i++) mu += x[i];
      mu /= d;
      var v = 0;
      for (i = 0; i < d; i++) { var s = x[i] - mu; v += s * s; }
      var rstd = 1 / Math.sqrt(v / d + 1e-5);
      for (i = 0; i < d; i++) out[i] = (x[i] - mu) * rstd * g[i] + b[i];
    }
    // W tersimpan (keluar x masuk) baris-kontigu
    function matvec(W, bias, x, nIn, nOut, out) {
      for (var j = 0; j < nOut; j++) {
        var s = bias ? bias[j] : 0, awal = j * nIn;
        for (var i = 0; i < nIn; i++) s += W[awal + i] * x[i];
        out[j] = s;
      }
    }

    function jawab(teks, opts) {
      opts = opts || {};
      var suhu = opts.suhu || 0, maks = opts.maks || 18, topK = opts.topK || 8;
      var acak = opts.acak || Math.random;
      var tanya = tokenize(teks).slice(-14);
      if (!tanya.length) tanya = [id["vella"]];
      var seq = [id["<tanya>"]].concat(tanya, [id["<vella>"]]);

      var Kc = [], Vc = [], i;
      for (i = 0; i < L; i++) { Kc.push(new Float32Array(ctx * d)); Vc.push(new Float32Array(ctx * d)); }
      var x = new Float32Array(d), h = new Float32Array(d),
          qkv = new Float32Array(3 * d), o = new Float32Array(d),
          tmp = new Float32Array(Math.max(d, ff)), u = new Float32Array(ff),
          logits = new Float32Array(vocab.length), pos = 0;

      function langkah(token, perluLogits) {
        var j, l, hd, t, c;
        for (j = 0; j < d; j++) x[j] = T.emb[token * d + j] + T.pos[pos * d + j];
        for (l = 0; l < L; l++) {
          ln(x, T[l + ".ln1g"], T[l + ".ln1b"], h);
          matvec(T[l + ".wqkv"], T[l + ".bqkv"], h, d, 3 * d, qkv);
          for (j = 0; j < d; j++) {
            Kc[l][pos * d + j] = qkv[d + j];
            Vc[l][pos * d + j] = qkv[2 * d + j];
          }
          o.fill(0);
          for (hd = 0; hd < H; hd++) {
            var skor = [], maksS = -Infinity;
            for (t = 0; t <= pos; t++) {
              var s = 0;
              for (c = 0; c < dh; c++)
                s += qkv[hd * dh + c] * Kc[l][t * d + hd * dh + c];
              s /= Math.sqrt(dh);
              skor.push(s); if (s > maksS) maksS = s;
            }
            var jumlah = 0;
            for (t = 0; t <= pos; t++) { skor[t] = Math.exp(skor[t] - maksS); jumlah += skor[t]; }
            for (t = 0; t <= pos; t++) {
              var a = skor[t] / jumlah;
              for (c = 0; c < dh; c++)
                o[hd * dh + c] += a * Vc[l][t * d + hd * dh + c];
            }
          }
          matvec(T[l + ".wo"], T[l + ".bo"], o, d, d, tmp);
          for (j = 0; j < d; j++) x[j] += tmp[j];
          ln(x, T[l + ".ln2g"], T[l + ".ln2b"], h);
          matvec(T[l + ".w1"], T[l + ".b1"], h, d, ff, u);
          for (j = 0; j < ff; j++) u[j] = u[j] / (1 + Math.exp(-u[j])); // SiLU
          matvec(T[l + ".w2"], T[l + ".b2"], u, ff, d, tmp);
          for (j = 0; j < d; j++) x[j] += tmp[j];
        }
        pos++;
        if (!perluLogits) return null;
        ln(x, T.lng, T.lnb, h);
        matvec(T.emb, T.outb, h, d, vocab.length, logits);
        logits[id["<pad>"]] = logits[id["<tanya>"]] =
          logits[id["<vella>"]] = logits[id["<takkenal>"]] = -Infinity;
        return logits;
      }

      var lg = null;
      seq.forEach(function (tk, i2) { lg = langkah(tk, i2 === seq.length - 1); });
      var keluar = [];
      for (var n = 0; n < maks && pos < ctx; n++) {
        var pilih;
        if (suhu <= 0) {
          pilih = 0;
          for (i = 1; i < lg.length; i++) if (lg[i] > lg[pilih]) pilih = i;
        } else {
          var urut = Array.from(lg.keys()).sort(function (a, b) { return lg[b] - lg[a]; })
                       .slice(0, topK);
          var bobot = urut.map(function (k) { return Math.exp((lg[k] - lg[urut[0]]) / suhu); });
          var tot = bobot.reduce(function (a, b) { return a + b; }, 0);
          var r = acak() * tot; pilih = urut[urut.length - 1];
          for (i = 0; i < urut.length; i++) { r -= bobot[i]; if (r <= 0) { pilih = urut[i]; break; } }
        }
        if (pilih === id["<selesai>"]) break;
        keluar.push(vocab[pilih]);
        lg = langkah(pilih, true);
      }
      return keluar.join(" ");
    }

    return { jawab: jawab, tokenize: tokenize, vocab: vocab,
             info: { d: d, layers: L, heads: H, ff: ff, ctx: ctx } };
  }

  var api = { buat: buat };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  akar.VellaKata = api;
})(typeof window !== "undefined" ? window : globalThis);
