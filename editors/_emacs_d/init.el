;;; early-init.el --- init entry -*- lexical-binding: t; -*-

;; Keep the launch directory for terminal starts; GUI starts use the home directory.
(unless (or (not (display-graphic-p))
            (getenv-internal "TERM" initial-environment)
            (getenv "WT_SESSION")
            (getenv "ConEmuPID")
            (getenv "SSH_TTY"))
  (with-current-buffer "*scratch*"
    (cd (or (and (eq system-type 'windows-nt)
                 (getenv "USERPROFILE"))
            "~"))))

;; use UTF-8 encoding
(set-language-environment "UTF-8")
(prefer-coding-system 'utf-8)

;; display, interation
(setq use-short-answers t)             ; 用 y/n 替代 yes/no（Emacs 28+ 原生）
(setq ring-bell-function 'ignore)      ; 关闭错误提示音与屏幕闪烁
(setq initial-scratch-message nil)     ; 清空 *scratch* 默认提示文字
;; 仅在编程与文本编辑模式显示行号，避免污染终端/目录视图
(add-hook 'prog-mode-hook #'display-line-numbers-mode)
(add-hook 'text-mode-hook #'display-line-numbers-mode)
(column-number-mode 1)                 ; 底部状态栏显示列号
(global-hl-line-mode 1)                ; 高亮当前行
(load-theme 'modus-vivendi-tinted t)

;; editting
(electric-pair-mode 1)                 ; 自动补全成对括号与引号
(delete-selection-mode 1)              ; 选中文字后直接输入即可替换
(global-auto-revert-mode 1)            ; 外部修改文件后自动刷新缓冲区
(save-place-mode 1)                    ; 记住每个文件上次光标停留的位置
(recentf-mode 1)                       ; 记录最近打开的文件（可用 C-x C-r 或后续绑定呼出）
; minibuffer vertical completion
(fido-vertical-mode 1)                 ; 开启 C-x C-f / M-x 的竖向候选列表与模糊匹配
(setq completions-detailed t)          ; 在 M-x / C-h v 补全时显示命令简介与快捷键

;; indent, whitespace
(setq-default indent-tabs-mode t)      ; 默认使用空格而非 Tab 缩进
(setq-default tab-width 4)             ; Tab 显示宽度为 4
(setq delete-trailing-lines t)         ; 配合 delete-trailing-whitespace 删除文末多余空行
(setq require-final-newline t)         ; 保存时确保文件末尾有且仅有一个换行符（空行）
(add-hook 'before-save-hook #'delete-trailing-whitespace) ; 保存前自动删除行尾空白与文末多余空行

;; files
; 将界面点击产生的 custom 设置隔离到单独文件
(setq custom-file (expand-file-name "custom.el" user-emacs-directory))
(when (file-exists-p custom-file) (load custom-file))
; separate back-up & auto-save files
(let ((backup-dir (expand-file-name "backups/" user-emacs-directory))
      (autosave-dir (expand-file-name "auto-saves/" user-emacs-directory)))
  (make-directory backup-dir t)
  (make-directory autosave-dir t)
  (setq backup-directory-alist `(("." . ,backup-dir)))
  (setq auto-save-file-name-transforms `((".*" ,autosave-dir t)))
  (setq create-lockfiles nil))         ; 禁用 .# 开头的锁文件（避免触发前端/构建工具热重载）

;; project
(require 'project)
(when (executable-find "rg")           ; 如果系统安装了 ripgrep，自动启用极速搜索
  (setq xref-search-program 'ripgrep)
  (setq grep-command "rg -nS --no-heading "))
(global-set-key (kbd "C-x C-r") #'recentf-open-files) ; 快速打开最近编辑过的文件
(global-set-key (kbd "M-o") #'other-window)           ; 用 Alt+o 替代繁琐的 C-x o 切换分屏窗口
(windmove-default-keybindings 'shift)                 ; 用 Shift + 方向键在分屏窗口间直接移动焦点

;; tree-sitter
(setq treesit-font-lock-level 4)       ; 开启最高级别的语法高亮细节
(setq treesit-language-source-alist
      '((python "https://github.com")
        (bash   "https://github.com")
        (json   "https://github.com")
        (yaml   "https://github.com")))
(setq major-mode-remap-alist
      '((python-mode . python-ts-mode)
        (bash-mode   . bash-ts-mode)
        (sh-mode     . bash-ts-mode)
        (json-mode   . json-ts-mode)
        (js-json-mode . json-ts-mode)
        (yaml-mode   . yaml-ts-mode)))

;; LSP (eglot)
(require 'eglot)
(setq eglot-autoshutdown t)            ; 关闭最后一个项目文件时自动退出后台语言服务器，省内存
(setq eglot-events-buffer-size 0)      ; 禁用庞大的 JSON-RPC 事件日志缓存，提升响应速度
(setq eglot-send-changes-idle-time 0.3) ; 停止输入 0.3 秒后再同步改动给 LSP，打字更跟手
(dolist (hook '(python-mode-hook
                python-ts-mode-hook
                sh-mode-hook
                bash-ts-mode-hook
                json-mode-hook
                json-ts-mode-hook
                js-json-mode-hook
                yaml-mode-hook
                yaml-ts-mode-hook))
  (add-hook hook #'eglot-ensure))
; 常用 LSP 快捷键（仅在 Eglot 激活时生效）
(with-eval-after-load 'eglot
  (define-key eglot-mode-map (kbd "C-c l r") #'eglot-rename)
  (define-key eglot-mode-map (kbd "C-c l a") #'eglot-code-actions)
  (define-key eglot-mode-map (kbd "C-c l f") #'eglot-format)
  (define-key eglot-mode-map (kbd "C-c l d") #'eldoc-doc-buffer))

;; language-specific indentation
;; - Python: 4 spaces (PEP 8)
;; - YAML / JSON: 2 spaces (YAML 语法严格禁止硬 Tab，否则解析报错)
;; - Shell / DOS Batch: keep global default Tab
(dolist (hook '(python-mode-hook python-ts-mode-hook))
  (add-hook hook (lambda ()
                   (setq-local indent-tabs-mode nil)
                   (setq-local tab-width 4))))

(dolist (hook '(yaml-mode-hook yaml-ts-mode-hook
                json-mode-hook json-ts-mode-hook js-json-mode-hook))
  (add-hook hook (lambda ()
                   (setq-local indent-tabs-mode nil)
                   (setq-local tab-width 2))))

;; compile & eshell
(require 'compile)
(setq compilation-scroll-output t)       ; 运行脚本/构建时自动滚动到底部查看最新输出
(add-hook 'compilation-filter-hook #'ansi-color-compilation-filter) ; 正确渲染终端彩色输出 (Emacs 28+)
;; 防止 Windows 下运行 M-x shell 时命令行回显重复
(setq comint-process-echoes t)
;; 快捷入口：
;; C-c c : 运行命令并捕获输出（如 python main.py、pytest、bash script.sh，支持点击报错行跳转）
;; C-c t : 打开跨平台内置终端 Eshell（支持普通文本复制、搜索 C-s，且 Windows/Linux 命令体验一致）
(global-set-key (kbd "C-c c") #'compile)
(global-set-key (kbd "C-c t") #'eshell)

;;; init.el ends here
