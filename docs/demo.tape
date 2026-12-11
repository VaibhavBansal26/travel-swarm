# Regenerate with: vhs docs/demo.tape   (needs an API key in .env)
Output docs/demo.gif

Set Shell "bash"
Set FontSize 15
Set Width 1200
Set Height 820
Set Padding 16
Set Theme "Catppuccin Mocha"
Set TypingSpeed 45ms
Set WaitTimeout 180s

Hide
Type "export PS1='$ ' && clear"
Enter
Show

Type "uv run travel-swarm"
Sleep 400ms
Enter
Wait+Screen /Choose a scenario/
Sleep 1.5s
Type "2"
Sleep 500ms
Enter
Wait+Screen /Suggested follow-up/
Sleep 5s
Enter
Sleep 2s
Wait+Line /you ›/
Sleep 5s
Type "/quit"
Enter
Sleep 1s
