<?php
require __DIR__ . '/auth.php';
start_session();
$err = '';
if ($_SERVER['REQUEST_METHOD'] === 'POST') {
    $u = trim((string)($_POST['login'] ?? ''));
    $p = (string)($_POST['password'] ?? '');
    $fails = $_SESSION['fails'] ?? 0;
    if ($fails >= 5 && time() - ($_SESSION['fail_at'] ?? 0) < 60) {
        $err = 'Забагато спроб. Зачекайте хвилину.';
    } elseif (isset(USERS[$u]) && password_verify($p, USERS[$u])) {
        session_regenerate_id(true);
        $_SESSION['user'] = $u;
        unset($_SESSION['fails'], $_SESSION['fail_at']);
        header('Location: /');
        exit;
    } else {
        $_SESSION['fails'] = $fails + 1;
        $_SESSION['fail_at'] = time();
        $err = 'Невірний логін або пароль';
    }
}
if (signed_in()) { header('Location: /'); exit; }
?><!doctype html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Вхід — аналіз датасетів</title>
<link rel="icon" href="/favicon.svg">
<style>
:root{--bg:#f4f6fb;--card:#fff;--text:#1b2233;--muted:#5c6b8a;--border:#dfe4ef;--primary:#1f4fd8;--err:#c92a2a}
@media (prefers-color-scheme:dark){:root{--bg:#0f1420;--card:#171e2e;--text:#e8ecf5;--muted:#97a3bd;--border:#2a3348;--primary:#5b84ff;--err:#ff6b6b}}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--text);font:17px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;padding:16px}
.card{width:100%;max-width:420px;background:var(--card);border:1px solid var(--border);border-radius:16px;padding:32px;box-shadow:0 10px 30px rgba(0,0,0,.06)}
h1{font-size:1.5rem;margin:0 0 6px}
p{margin:0 0 22px;color:var(--muted)}
label{display:block;font-weight:600;margin-bottom:16px}
input{display:block;width:100%;margin-top:6px;padding:12px 14px;font:inherit;color:inherit;background:transparent;border:1px solid var(--border);border-radius:10px}
input:focus{outline:2px solid var(--primary);outline-offset:1px}
button{width:100%;padding:13px;font:inherit;font-weight:700;color:#fff;background:var(--primary);border:0;border-radius:10px;cursor:pointer;margin-top:6px}
.err{color:var(--err);font-weight:600;margin:-6px 0 14px}
.wrap{width:100%;max-width:420px}
.bug{display:flex;align-items:center;justify-content:center;gap:8px;margin-top:14px;padding:11px;border:1px solid var(--border);border-radius:10px;color:var(--text);background:var(--card);text-decoration:none;font-weight:600}
.bug:hover{border-color:var(--primary);color:var(--primary)}
</style>
</head>
<body>
<div class="wrap">
<form class="card" method="post" autocomplete="on">
  <h1>Аналіз датасетів</h1>
  <p>Гетерогенна графова модель і показник EES. Увійдіть, щоб продовжити.</p>
  <?php if ($err): ?><div class="err"><?= htmlspecialchars($err) ?></div><?php endif; ?>
  <label>Логін<input name="login" required autofocus autocomplete="username" value="<?= htmlspecialchars($_POST['login'] ?? '') ?>"></label>
  <label>Пароль<input name="password" type="password" required autocomplete="current-password"></label>
  <button type="submit">Увійти</button>
</form>
<a class="bug" href="/report-bug.php?from=<?= rawurlencode('https://' . ($_SERVER['HTTP_HOST'] ?? 'ees.yamayu.com.ua') . '/login.php') ?>">🐞 Повідомити про баг</a>
</div>
</body>
</html>
