;;; early-init.el --- 早期初始化配置 -*- lexical-binding: t; -*-

;; 1. 启动期间调高垃圾回收（GC）阈值，避免频繁触发导致启动慢
(setq gc-cons-threshold most-positive-fixnum)
(add-hook 'emacs-startup-hook
          (lambda () (setq gc-cons-threshold (* 16 1024 1024)))) ; 启动后恢复为 16MB

;; 2. 阻止 package.el 在 init.el 之前自动初始化（由我们自己在 init.el 控制）
(setq package-enable-at-startup nil)

;; 3. 在窗口创建前关闭多余 UI 元素，防止界面闪烁
(push '(menu-bar-lines . 0) default-frame-alist)
(push '(tool-bar-lines . 0) default-frame-alist)
(push '(vertical-scroll-bars) default-frame-alist)

;; 4. 禁止启动画面与无意义的 Frame 缩放重绘
(setq inhibit-startup-screen t)
(setq frame-inhibit-implied-resize t)

;;; early-init.el ends here
