local windows = vim.fn.has("win32") == 1

-- Return the run command and, when needed, a separate compile command.
local function commands(ft, file)
  if ft == "c" or ft == "cpp" then
    local compiler = ft == "c" and "gcc" or "g++"
    local exe = vim.fn.tempname() .. (windows and ".exe" or "")
    return { exe }, { compiler, file, "-o", exe }
  elseif ft == "java" then
    local class = vim.fn.fnamemodify(file, ":t:r")
    return { "java", "-cp", ".", class }, { "javac", file }
  elseif ft == "python" then
    return { windows and "python" or "python3", file }
  elseif ft == "matlab" or ft == "octave" then
    return { "octave", file }
  elseif ft == "sh" or ft == "bash" then
    return { "bash", "./" .. vim.fs.basename(file) }
  elseif ft == "dosbatch" and windows then
    -- Expand the quoted path once, even if the filename contains % or &.
    return { "cmd.exe", "/d", "/v:off", "/s", "/c", '""%NVIM_BATCH_FILE%""' }
  elseif ft == "ps1" then
    return { windows and "powershell" or "pwsh", "-NoProfile", "-File", file }
  end
end

local function available(program)
  if vim.fn.executable(program) == 1 then
    return true
  end
  vim.notify("Cannot find executable " .. program, vim.log.levels.ERROR)
  return false
end

return function()
  local file = vim.api.nvim_buf_get_name(0)
  local ft = vim.bo.filetype
  if file == "" or vim.bo.buftype ~= "" then
    return vim.notify("Open a named source file first", vim.log.levels.WARN)
  end

  local run, compile = commands(ft, file)
  if not run then
    return vim.notify("No runner for " .. (ft ~= "" and ft or "this file"), vim.log.levels.WARN)
  end

  local saved, err = pcall(vim.cmd.write)
  if not saved then
    return vim.notify(err, vim.log.levels.ERROR)
  end

  local dir = vim.fs.dirname(file)
  if compile then
    if not available(compile[1]) then
      return
    end
    local started, process = pcall(vim.system, compile, { cwd = dir, text = true })
    if not started then
      return vim.notify(process, vim.log.levels.ERROR)
    end
    local result = process:wait()
    if result.code ~= 0 or result.signal ~= 0 then
      local output = (result.stdout or "") .. (result.stderr or "")
      return vim.notify("Compilation failed\n" .. output, vim.log.levels.ERROR)
    end
  end

  if not available(run[1]) then
    return
  end
  local opts = { cwd = dir, term = true }
  if ft == "dosbatch" then
    opts.env = { NVIM_BATCH_FILE = file }
  end
  vim.cmd("botright 12new")
  local started, job = pcall(vim.fn.jobstart, run, opts)
  if not started or job <= 0 then
    vim.cmd.close()
    return vim.notify(started and "Could not start " .. run[1] or job, vim.log.levels.ERROR)
  end
  vim.cmd.startinsert()
end
