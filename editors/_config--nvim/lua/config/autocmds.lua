-- Snacks opens the directory buffer first, then uses the working directory on reopen.
vim.api.nvim_create_autocmd("BufEnter", {
  once = true,
  callback = function(event)
    if vim.fn.argc() == 1 and vim.fn.isdirectory(event.file) == 1 then
      vim.api.nvim_set_current_dir(event.file)
    end
  end,
  desc = "Use a single directory argument as the working directory",
})

local function clean_before_save(event)
  local buf = event.buf
  local opts = vim.bo[buf]
  if opts.buftype ~= "" or opts.binary or not opts.modifiable then
    return
  end

  local view = vim.fn.winsaveview()
  -- Neovim already handles explicit trim_trailing_whitespace rules.
  local config = vim.b[buf].editorconfig or {}
  if config.trim_trailing_whitespace == nil then
    vim.cmd([[silent keepjumps keeppatterns %s/\s\+$//e]])
  end

  -- 'fixendofline' terminates the last line. A visible blank line needs its own row.
  local last = vim.fn.prevnonblank("$")
  local count = vim.api.nvim_buf_line_count(buf)
  if last > 0 and config.insert_final_newline == "false" then
    if count > last then
      vim.api.nvim_buf_set_lines(buf, last, -1, false, {})
    end
  elseif count ~= last + 1 or vim.fn.getline("$") ~= "" then
    vim.api.nvim_buf_set_lines(buf, last, -1, false, { "" })
  end
  vim.fn.winrestview(view)
end

vim.api.nvim_create_autocmd("BufWritePre", {
  group = vim.api.nvim_create_augroup("CleanBeforeSave", { clear = true }),
  callback = clean_before_save,
  desc = "Trim trailing whitespace and keep one blank line at EOF",
})
