-- Generated numbers reach the text as "-0.04", which LaTeX sets with a hyphen. Set a true minus sign instead.
-- Only a hyphen that starts a word and is followed by a digit is a sign, so ranges such as "3-5" are left alone.
function Str(el)
  local open, rest = el.text:match("^([%[%(]*)%-(%d.*)$")
  if open then
    return { pandoc.Str(open), pandoc.Math("InlineMath", "-"), pandoc.Str(rest) }
  end
end
