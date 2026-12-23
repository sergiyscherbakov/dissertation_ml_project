<?php
// Віддає файли застосунку з каталогу app/ лише після входу
require __DIR__ . '/auth.php';
$path = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH) ?: '/';
$path = rawurldecode($path);
if (!signed_in()) {
    if ($path === '/favicon.svg') { $file = __DIR__ . '/app/favicon.svg'; }
    else {
        if (str_starts_with($path, '/data/') || str_starts_with($path, '/assets/')) { http_response_code(401); exit; }
        header('Location: /login.php');
        exit;
    }
}
$root = realpath(__DIR__ . '/app');
$rel = ltrim($path, '/');
if ($rel === '') $rel = 'index.html';
$file = $file ?? realpath($root . '/' . $rel);
if (!$file || !str_starts_with($file, $root . DIRECTORY_SEPARATOR) || !is_file($file)) {
    $file = $root . '/index.html';   // маршрути односторінкового застосунку
}
$types = ['html' => 'text/html; charset=utf-8', 'js' => 'application/javascript; charset=utf-8', 'css' => 'text/css; charset=utf-8',
          'json' => 'application/json; charset=utf-8', 'svg' => 'image/svg+xml', 'png' => 'image/png', 'ico' => 'image/x-icon',
          'woff2' => 'font/woff2'];
$ext = strtolower(pathinfo($file, PATHINFO_EXTENSION));
header('Content-Type: ' . ($types[$ext] ?? 'application/octet-stream'));
header('X-Robots-Tag: noindex, nofollow');
if ($ext === 'html') header('Cache-Control: no-cache');
elseif (str_contains($file, DIRECTORY_SEPARATOR . 'assets' . DIRECTORY_SEPARATOR)) header('Cache-Control: private, max-age=31536000, immutable');
else header('Cache-Control: private, no-cache');
$mtime = filemtime($file);
$etag = '"' . dechex($mtime) . '-' . dechex(filesize($file)) . '"';
header('ETag: ' . $etag);
if (($_SERVER['HTTP_IF_NONE_MATCH'] ?? '') === $etag) { http_response_code(304); exit; }
if (in_array($ext, ['json', 'js', 'css', 'html', 'svg', 'bin'], true) && str_contains($_SERVER['HTTP_ACCEPT_ENCODING'] ?? '', 'gzip')) {
    $gz = $file . '.gz';
    header('Content-Encoding: gzip');
    header('Vary: Accept-Encoding');
    if (is_file($gz) && filemtime($gz) >= $mtime) { readfile($gz); exit; }
    echo gzencode(file_get_contents($file), 6);
    exit;
}
readfile($file);
