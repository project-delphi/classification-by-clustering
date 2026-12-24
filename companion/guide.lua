-- The student guide has one source for the web page and the PDF. This filter gives both the same signposts:
--   ## Heading {.extra gist="what it adds"}   an optional section. Both formats say so under the heading; on the web
--                                             page, guide.js also folds the section.
--   ::: {.sitting} / ::: {.sitting-end}       the boxes that open and close a sitting. guide.scss styles them on the
--                                             page; the PDF uses the environments of the same names in index.qmd.
--   [the answer]{.reveal}                     the answer to a question in the text. guide.js puts it behind a button; the
--                                             PDF moves it to a footnote.
local latex = FORMAT:match("latex") ~= nil

local function optional(h)
  if not h.classes:includes("extra") then return nil end
  local words = pandoc.List({ pandoc.Strong({ pandoc.Str("Optional.") }), pandoc.Space() })
  words:extend(pandoc.read(h.attributes.gist or "", "markdown").blocks[1].content)
  h.attributes.gist = nil
  local note = pandoc.Para(words)
  return { h, latex and note or pandoc.Div({ note }, { class = "extra-note" }) }
end

local function sitting(d)
  if not latex then
    if not d.classes:includes("sitting") then return nil end
    local title = d.content[1].content[1].content -- "Sitting 1 of 5: Cells." stands on its own line here, as a title
    title[#title].text = title[#title].text:gsub("%.$", "")
    return d
  end
  for _, name in ipairs({ "sitting", "sitting-end" }) do
    if d.classes:includes(name) then
      local env = name:gsub("-", "")
      local out = pandoc.List({ pandoc.RawBlock("latex", "\\begin{" .. env .. "}") })
      out:extend(d.content)
      out:insert(pandoc.RawBlock("latex", "\\end{" .. env .. "}"))
      d.content = out
      return d
    end
  end
end

local function answer(s)
  if latex and s.classes:includes("reveal") then return pandoc.Note({ pandoc.Para(s.content) }) end
end

return { { Header = optional, Div = sitting, Span = answer } }
