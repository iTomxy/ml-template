-- Settings carried over from vim/vimrc.
vim.opt.autoread = true
vim.opt.backspace = { "indent", "eol", "start" }
vim.opt.fixendofline = true -- Terminate the last line using the buffer's fileformat.

-- Keep undo history between Neovim sessions.
vim.opt.undofile = true
local undo_dir = vim.fn.stdpath("data") .. "/undo"
vim.fn.mkdir(undo_dir, "p")
vim.opt.undodir = undo_dir

-- Search behavior.
vim.opt.hlsearch = true
vim.opt.incsearch = true
vim.opt.ignorecase = true
vim.opt.smartcase = true

-- Indentation defaults, with the Vim config's Python and HTML/XML exceptions.
vim.opt.tabstop = 4
vim.opt.softtabstop = 4
vim.opt.shiftwidth = 4
vim.opt.expandtab = false
vim.opt.smartindent = true
vim.opt.cindent = true

vim.api.nvim_create_autocmd("FileType", {
  pattern = "python",
  callback = function()
    vim.opt_local.expandtab = true
  end,
})

vim.api.nvim_create_autocmd("FileType", {
  pattern = { "xml", "html" },
  callback = function()
    vim.opt_local.tabstop = 2
    vim.opt_local.softtabstop = 2
    vim.opt_local.shiftwidth = 2
  end,
})

-- Match the comment leaders customized in vim/vimrc.
local commentstrings = {
  c = "// %s",
  cpp = "// %s",
  java = "// %s",
  python = "# %s",
  sh = "# %s",
  ps1 = "# %s",
  lua = "-- %s",
  sql = "-- %s",
  matlab = "% %s",
  tex = "% %s",
  dosbatch = "@REM %s",
  beancount = "; %s",
}

vim.api.nvim_create_autocmd("FileType", {
  pattern = vim.tbl_keys(commentstrings),
  callback = function(event)
    vim.bo[event.buf].commentstring = commentstrings[vim.bo[event.buf].filetype]
  end,
})

-- Display and folding settings.
vim.opt.number = true
vim.opt.ruler = true
vim.opt.showcmd = true
vim.opt.showmode = true
vim.opt.showmatch = true
vim.opt.cursorline = true
vim.opt.listchars = {
  precedes = "«",
  extends = "»",
  tab = "| ",
  eol = "┐",
  space = "·",
}
vim.opt.foldenable = true
vim.opt.foldmethod = "manual"
vim.opt.foldlevel = 1
vim.opt.foldlevelstart = 1
