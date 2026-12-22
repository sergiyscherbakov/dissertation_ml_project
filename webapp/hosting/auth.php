<?php
// Спільне для входу: сесія і перелік облікових записів (логін => хеш пароля)
const USERS = [
    'student' => '$2y$10$GU4ti.3g4nESJpWjAEO7cud6/gH/DGOp7o7j/ufY7XVt/eUVJoP06',
];

function start_session(): void {
    if (session_status() === PHP_SESSION_ACTIVE) return;
    session_name('ees_sid');
    session_set_cookie_params(['lifetime' => 0, 'path' => '/', 'secure' => !empty($_SERVER['HTTPS']), 'httponly' => true, 'samesite' => 'Lax']);
    session_start();
}

function signed_in(): bool {
    start_session();
    return !empty($_SESSION['user']);
}
