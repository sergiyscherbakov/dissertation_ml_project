<?php
// Повідомлення про баг або помилку з субдомену ees.yamayu.com.ua.
// Форма та сама, що на головному домені (https://yamayu.com.ua/report-bug), і надсилається
// в той самий обробник https://yamayu.com.ua/api/bug/report. Він сам кладе звернення в архів
// /bag/ees.yamayu.com.ua/<дата>/<номер> або /errors/ees.yamayu.com.ua/<дата>/<номер> (за полем «Сторінка»),
// шле лист і сповіщення в Telegram. Вхід для повідомлення не потрібен.
header('X-Robots-Tag: noindex, nofollow');
$self = 'https://' . ($_SERVER['HTTP_HOST'] ?? 'ees.yamayu.com.ua');
$from = (string)($_GET['from'] ?? '');
if ($from === '') $from = (string)($_SERVER['HTTP_REFERER'] ?? '');
if (!preg_match('#^https://ees\.yamayu\.com\.ua(/|$)#i', $from) || str_contains($from, '/report-bug')) $from = '';
$back = $from !== '' ? $from : $self . '/';
$h = fn(string $s) => htmlspecialchars($s, ENT_QUOTES);
?><!doctype html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Повідомити про баг або помилку — аналіз датасетів</title>
<link rel="icon" href="/favicon.svg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=PT+Serif:wght@400;700&family=Playfair+Display:wght@700&display=swap" rel="stylesheet">
<style>
/* Стилі форми скопійовано з головного домену (static/css/main.*.css, правила .bug-*) */
*{box-sizing:border-box}
body{margin:0;background:#f4efe6;color:#1a1814;font-family:"PT Serif",serif;font-size:16px}
.bug-page{margin:0 auto;max-width:1200px;padding:24px 20px 48px}
.bug-card{background:#faf6ee;border:2px solid #d9541e;margin:0 auto;max-width:680px;padding:26px 32px 32px}
.bug-back{color:#5a544a;display:inline-block;font-size:.88rem;margin-bottom:14px;text-decoration:none}
.bug-back:hover{text-decoration:underline}
.bug-h1{font-family:"Playfair Display",serif;font-size:1.7rem;line-height:1.25;margin:0 0 8px}
.bug-note{color:#5a544a;font-size:.88rem;line-height:1.45;margin:0 0 16px}
.bug-label{display:block;font-size:.9rem;font-weight:700;margin:14px 0 5px}
.bug-label small{color:#6b655b;display:block;font-size:.8rem;font-weight:400;line-height:1.4;margin-top:2px}
.bug-req{color:#c22f0a;font-size:.75rem;text-transform:uppercase}
.bug-input{background:#fff;border:1px solid #b9b2a4;box-sizing:border-box;font-family:"PT Serif",serif;font-size:.95rem;margin:0;padding:9px 10px;width:100%;color:#1a1814}
.bug-input:focus{outline:2px solid #d9541e;outline-offset:-1px}
.bug-body{line-height:1.5;resize:vertical}
.bug-kinds{border:0;margin:14px 0 0;padding:0}
.bug-kind-row{display:grid;gap:10px;grid-template-columns:1fr 1fr}
.bug-kind{align-items:center;background:#fff;border:2px solid #d8d2c4;cursor:pointer;display:grid;gap:2px 8px;grid-template-areas:"icon title" "hint hint";grid-template-columns:auto 1fr;padding:10px 12px;transition:border-color .15s,background .15s;position:relative}
.bug-kind:hover{border-color:#b9b2a4}
.bug-kind.is-on{background:#fff6ef;border-color:#d9541e}
.bug-kind input{height:0;opacity:0;position:absolute;width:0}
.bug-kind input:focus-visible~.bug-kind-icon{outline:2px solid #d9541e}
.bug-kind-icon{font-size:1.3rem;grid-area:icon}
.bug-kind-title{font-size:.98rem;font-weight:700;grid-area:title}
.bug-kind-hint{color:#6b655b;font-size:.78rem;grid-area:hint;line-height:1.35}
.bug-file-input{display:block;font-size:.85rem;margin-top:4px}
.bug-picked{display:grid;gap:6px;list-style:none;margin:10px 0 0;padding:0}
.bug-picked li{align-items:center;background:#fff;border:1px solid #e0dacd;display:grid;font-size:.82rem;gap:10px;grid-template-columns:42px 1fr auto auto;padding:5px 8px}
.bug-picked li.is-bad{background:#fff2ee;border-color:#c22f0a}
.bug-picked img{display:block;height:42px;object-fit:cover;width:42px}
.bug-picked-doc{font-size:1.5rem;text-align:center}
.bug-picked-name{overflow-wrap:anywhere}
.bug-picked-size{color:#6b655b;white-space:nowrap}
.bug-picked-del{background:none;border:0;color:#9a948a;cursor:pointer;font-size:1rem;line-height:1;padding:4px 6px}
.bug-picked-del:hover{color:#c22f0a}
.bug-opt{color:#6b655b;font-size:.75rem;text-transform:uppercase}
.bug-label small.bug-opt{display:inline;margin:0}
.bug-trap{height:1px;left:-9999px;opacity:0;position:absolute;width:1px}
.bug-warn{background:#fff8e1;border-left:4px solid #e8a33d;color:#4a4438;font-size:.85rem;line-height:1.5;margin:16px 0;padding:10px 12px}
.bug-warn ul{margin:6px 0 0 18px;padding:0}
.bug-err{color:#c22f0a;font-size:.82rem;margin:4px 0 0}
.bug-err-send{background:#fff2ee;border-left:4px solid #c22f0a;font-size:.88rem;line-height:1.45;padding:10px 12px}
.bug-actions{align-items:center;display:flex;gap:10px;margin-top:18px}
.bug-btn-main{background:#d9541e;border:1px solid #c93a0e;color:#fff;cursor:pointer;font-family:"PT Serif",serif;font-size:.95rem;font-weight:700;padding:10px 22px}
.bug-btn-main:hover:not(:disabled){background:#c93a0e}
.bug-btn-main:disabled{cursor:default;opacity:.6}
.bug-btn-ghost{background:#0000;border:1px solid #b9b2a4;color:#5a544a;cursor:pointer;font-family:"PT Serif",serif;font-size:.9rem;padding:10px 18px;text-decoration:none;display:inline-block}
.bug-btn-ghost:hover{background:#efeadd}
.bug-done{text-align:center}
.bug-done .bug-note,.bug-done .bug-warn{text-align:left}
.bug-done-icon{font-size:2.6rem;line-height:1;margin-bottom:8px}
[hidden]{display:none!important}
@media (max-width:700px){.bug-page{padding:14px 10px 32px}.bug-card{padding:20px 16px 24px}.bug-h1{font-size:1.35rem}.bug-kind-row{grid-template-columns:1fr}.bug-actions{align-items:stretch;flex-direction:column}.bug-actions button,.bug-actions a{width:100%;text-align:center}}
</style>
</head>
<body>
<div class="bug-page">
  <div class="bug-card" id="form-card">
    <a class="bug-back" href="<?= $h($back) ?>">← Повернутися до аналізу датасетів</a>
    <form class="bug-form" id="bug-form" novalidate>
      <h1 class="bug-h1">🐞 Повідомити про баг або помилку</h1>
      <p class="bug-note">Знайшли щось зламане — розкажіть. Чим точніше опис, тим швидше це полагодять. Входити в акаунт не треба.</p>
      <fieldset class="bug-kinds">
        <legend class="bug-label">Про що повідомляєте? <b class="bug-req">обовʼязково</b></legend>
        <div class="bug-kind-row">
          <label class="bug-kind"><input type="radio" name="bug-kind" value="bug"><span class="bug-kind-icon">🐞</span><span class="bug-kind-title">Баг</span><span class="bug-kind-hint">Працює, але не так, як має: зʼїхала верстка, кнопка робить не те, дані неправильні.</span></label>
          <label class="bug-kind"><input type="radio" name="bug-kind" value="error"><span class="bug-kind-icon">⚠️</span><span class="bug-kind-title">Помилка</span><span class="bug-kind-hint">Показало повідомлення про помилку, біла сторінка, нічого не сталося після натискання.</span></label>
        </div>
      </fieldset>
      <p class="bug-err" data-err="kind" hidden></p>

      <label class="bug-label" for="bug-name">Як до вас звертатися <b class="bug-req">обовʼязково</b><small>Імені досить — воно піде в лист із відповіддю.</small></label>
      <input id="bug-name" class="bug-input" maxlength="80" placeholder="Ваше імʼя">
      <p class="bug-err" data-err="name" hidden></p>

      <label class="bug-label" for="bug-subject">Назва проблеми <b class="bug-req">обовʼязково</b><small>Одним рядком. Наприклад: «Кнопка “Замовити” не спрацьовує».</small></label>
      <input id="bug-subject" class="bug-input" maxlength="200" placeholder="Коротко: що саме не працює">
      <p class="bug-err" data-err="subject" hidden></p>

      <label class="bug-label" for="bug-body">Що сталося <b class="bug-req">обовʼязково</b><small>Крок за кроком: що робили, що очікували, що побачили насправді.</small></label>
      <textarea id="bug-body" class="bug-input bug-body" rows="9" placeholder="Опишіть по кроках, що ви робили:
1. Відкрив сторінку …
2. Натиснув «…»
3. Очікував побачити …, а побачив …

Якщо на екрані було повідомлення про помилку — перепишіть його дослівно."></textarea>
      <p class="bug-err" data-err="body" hidden></p>

      <label class="bug-label" for="bug-url">Сторінка, де це сталося <b class="bug-req">обовʼязково</b><small>Повна адреса, разом із https:// — скопіюйте з адресного рядка. Підставлено ту, з якої ви перейшли сюди.</small></label>
      <input id="bug-url" class="bug-input" value="<?= $h($from) ?>" placeholder="https://ees.yamayu.com.ua/…">
      <p class="bug-err" data-err="page_url" hidden></p>

      <label class="bug-label" for="bug-contact">Ваша пошта <b class="bug-req">обовʼязково</b><small>На неї прийде лист, коли проблему виправлять.</small></label>
      <input id="bug-contact" class="bug-input" type="email" placeholder="you@example.com">
      <p class="bug-err" data-err="contact" hidden></p>

      <label class="bug-label" for="bug-phone">Телефон, привʼязаний до Telegram <small class="bug-opt">не обовʼязково</small><small>Якщо ви входили на сайт через Telegram з цим номером, відповідь прийде ще й у Telegram від нашого бота.</small></label>
      <input id="bug-phone" class="bug-input" type="tel" placeholder="+380 XX XXX XX XX">
      <p class="bug-err" data-err="phone" hidden></p>

      <label class="bug-label" for="bug-files">Скриншоти або файли <small class="bug-opt">не обовʼязково</small><small>Покажіть, де саме проблема — обведіть місце на зображенні. До 5 файлів, кожен до 5 МБ, разом до 10 МБ. JPG, PNG, WEBP, GIF, PDF, TXT, CSV, ZIP. Файли можна додавати по одному — попередні залишаються.</small></label>
      <input id="bug-files" class="bug-file-input" type="file" multiple accept="image/*,.pdf,.txt,.csv,.log,.zip">
      <p class="bug-note" id="bug-max" hidden>Більше 5 файлів не приймаємо — приберіть зайвий, щоб додати інший.</p>
      <ul class="bug-picked" id="bug-picked" hidden></ul>
      <input class="bug-trap" type="text" name="website" id="bug-trap" tabindex="-1" autocomplete="off" aria-hidden="true">

      <p class="bug-warn">⚠️ Це повідомлення йде листом адміністратору і не створює тікет: у системі звернень його не буде, стежити за статусом ніде. Потрібне листування зі статусом — створіть звернення в розділі «Підтримка» кабінету.</p>
      <p class="bug-err bug-err-send" data-err="send" hidden></p>
      <div class="bug-actions">
        <button class="bug-btn-main" type="submit" id="bug-submit">Надіслати</button>
        <a class="bug-btn-ghost" href="<?= $h($back) ?>">Скасувати</a>
      </div>
    </form>
  </div>

  <div class="bug-card bug-done" id="done-card" hidden>
    <div class="bug-done-icon">✅</div>
    <h1 class="bug-h1" id="done-title">Дякуємо, повідомлення прийнято</h1>
    <p class="bug-note" id="done-text"></p>
    <p class="bug-warn" id="done-mail" hidden>⚠️ Лист адміністратору відправити не вдалося, але саме повідомлення збережене на сервері й не загубиться. Якщо справа термінова — продублюйте на пошту адміністрації.</p>
    <p class="bug-warn">⚠️ Зверніть увагу: це <b>не тікет</b>. Повідомлення не зберігається в системі звернень, тож ви не побачите його ні в кабінеті, ні в розділі «Підтримка», і статус у нього не зʼявиться.</p>
    <p class="bug-note" id="done-reply"></p>
    <div class="bug-warn" id="done-warn" hidden>Частину файлів не додано:<ul></ul></div>
    <div class="bug-actions"><a class="bug-btn-main" href="<?= $h($back) ?>" style="text-decoration:none">← Повернутися до аналізу датасетів</a></div>
  </div>
</div>
<script>
(function () {
  var API = 'https://yamayu.com.ua/api/bug/report';
  var MAX = 5, BIG = 5 * 1024 * 1024;
  var KINDS = { bug: 'Баг', error: 'Помилка' };
  var kind = '', files = [], dirty = false, done = false;
  var $ = function (id) { return document.getElementById(id); };
  var form = $('bug-form');

  document.querySelectorAll('.bug-kind input').forEach(function (r) {
    r.addEventListener('change', function () {
      kind = r.value;
      document.querySelectorAll('.bug-kind').forEach(function (l) { l.classList.toggle('is-on', l.contains(r)); });
      setErr('kind', '');
    });
  });
  form.addEventListener('input', function () { dirty = true; });
  window.addEventListener('beforeunload', function (e) {
    if (done || !(dirty || files.length)) return;
    e.preventDefault(); e.returnValue = '';
  });

  function size(n) { return n > 1048576 ? (n / 1024 / 1024).toFixed(1) + ' МБ' : Math.round(n / 1024) + ' КБ'; }
  function drawFiles() {
    var ul = $('bug-picked');
    ul.innerHTML = '';
    ul.hidden = !files.length;
    $('bug-max').hidden = files.length < MAX;
    $('bug-files').disabled = files.length >= MAX;
    files.forEach(function (f, i) {
      var li = document.createElement('li');
      if (f.tooBig) li.className = 'is-bad';
      var pic;
      if (f.url) { pic = document.createElement('img'); pic.src = f.url; pic.alt = ''; }
      else { pic = document.createElement('span'); pic.className = 'bug-picked-doc'; pic.textContent = '📄'; }
      var nm = document.createElement('span'); nm.className = 'bug-picked-name'; nm.textContent = f.name;
      var sz = document.createElement('span'); sz.className = 'bug-picked-size'; sz.textContent = size(f.size) + (f.tooBig ? ' — завеликий' : '');
      var del = document.createElement('button'); del.type = 'button'; del.className = 'bug-picked-del'; del.title = 'Прибрати'; del.textContent = '✕';
      del.onclick = function () { if (f.url) URL.revokeObjectURL(f.url); files.splice(i, 1); drawFiles(); };
      li.append(pic, nm, sz, del);
      ul.appendChild(li);
    });
  }
  $('bug-files').addEventListener('change', function (e) {
    var picked = Array.prototype.slice.call(e.target.files || []);
    e.target.value = '';
    picked.forEach(function (t) {
      if (files.length >= MAX) return;
      if (files.some(function (x) { return x.name === t.name && x.size === t.size; })) return;
      files.push({ file: t, name: t.name, size: t.size, tooBig: t.size > BIG, url: t.type.indexOf('image/') === 0 ? URL.createObjectURL(t) : '' });
    });
    drawFiles();
  });

  function setErr(k, msg) {
    var p = document.querySelector('[data-err="' + k + '"]');
    if (!p) return;
    p.textContent = msg || '';
    p.hidden = !msg;
  }
  function showErrs(errs) {
    ['kind', 'name', 'subject', 'body', 'page_url', 'contact', 'phone', 'send'].forEach(function (k) { setErr(k, errs[k]); });
    var first = document.querySelector('.bug-err:not([hidden])');
    if (first) first.scrollIntoView({ block: 'center', behavior: 'smooth' });
  }

  form.addEventListener('submit', function (e) {
    e.preventDefault();
    var v = function (id) { return $(id).value.trim(); };
    var errs = {};
    if (!kind) errs.kind = 'Оберіть, про що повідомляєте: баг чи помилка';
    if (v('bug-name').length < 2) errs.name = 'Вкажіть, як до вас звертатися — від 2 символів';
    if (v('bug-subject').length < 5) errs.subject = 'Коротко назвіть проблему — від 5 символів';
    if (v('bug-body').length < 20) errs.body = 'Опишіть докладніше, що сталося — від 20 символів';
    if (!v('bug-contact')) errs.contact = 'Вкажіть пошту — на неї прийде відповідь';
    else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(v('bug-contact'))) errs.contact = 'Вкажіть коректну адресу пошти';
    if (!v('bug-url')) errs.page_url = 'Вкажіть сторінку, де це сталося';
    else if (!/^https?:\/\//i.test(v('bug-url'))) errs.page_url = 'Вкажіть повну адресу, разом із https://';
    showErrs(errs);
    if (Object.keys(errs).length) return;

    var fd = new FormData();
    fd.append('kind', kind);
    fd.append('name', v('bug-name'));
    fd.append('subject', v('bug-subject'));
    fd.append('body', v('bug-body'));
    fd.append('contact', v('bug-contact'));
    fd.append('phone', v('bug-phone'));
    fd.append('page_url', v('bug-url'));
    fd.append('website', $('bug-trap').value || '');
    files.slice(0, MAX).forEach(function (f) { fd.append('files[]', f.file); });

    var btn = $('bug-submit');
    btn.disabled = true; btn.textContent = 'Надсилання…';
    fetch(API, { method: 'POST', body: fd })
      .then(function (r) { return r.json(); })
      .catch(function () { return { error: 'Помилка мережі. Повідомлення не надіслане.' }; })
      .then(function (r) {
        btn.disabled = false; btn.textContent = 'Надіслати';
        if (r.errors) return showErrs(r.errors);
        if (r.error || !r.ok) return showErrs({ send: r.error || 'Повідомлення не надіслане. Спробуйте ще раз.' });
        done = true;
        showDone(r, v('bug-contact'));
      });
  });

  function showDone(r, mail) {
    $('form-card').hidden = true;
    $('done-card').hidden = false;
    $('done-title').textContent = r.sent ? 'Дякуємо, повідомлення прийнято' : 'Дякуємо, повідомлення збережене';
    var t = $('done-text');
    t.textContent = 'Повідомлення про ';
    var b = document.createElement('b'); b.textContent = (KINDS[r.kind] || KINDS[kind]).toLowerCase(); t.appendChild(b);
    t.append(' записане' + (r.files > 0 ? ' разом із ' + r.files + ' ' + (r.files === 1 ? 'файлом' : 'файлами') : '') +
      (r.sent ? ' і надіслане на пошту адміністрації.' : '.'));
    if (r.number) t.append(' Номер звернення: ' + (String(r.number).match(/^\d+$/) ? '№' + r.number : r.number) + '.');
    $('done-mail').hidden = !!r.sent;
    var rep = $('done-reply');
    rep.textContent = 'Якщо знадобляться подробиці, вам напишуть на ';
    var mb = document.createElement('b'); mb.textContent = mail; rep.append(mb, '.');
    if ((r.warnings || []).length) {
      var w = $('done-warn'); w.hidden = false;
      r.warnings.forEach(function (x) { var li = document.createElement('li'); li.textContent = x; w.querySelector('ul').appendChild(li); });
    }
    window.scrollTo(0, 0);
  }
})();
</script>
</body>
</html>
