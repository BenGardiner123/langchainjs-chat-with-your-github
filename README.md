![chat_ur_repo](https://github.com/BenGardiner123/langchainjs-chat-with-your-github/assets/61527372/7ecdb395-d286-47a9-9553-7ad5e34a9b30)

# Langchain Chat with Your Github

This repository showcases an exciting implementation of Langchain.js, enabling you to have interactive conversations with a GitHub repository using JavaScript. With this setup, you can extract information, ask questions, and gain insights from the repository's content.

## Getting Started

To use this Langchain Chat with Your Github repository, follow these steps:

1. Install [Node.js](https://nodejs.org) 22.18 or newer.
2. Clone this repository to your local machine.
3. Install the dependencies by running `npm install`.
4. Create a `.env` file in the root directory of the project:

   ```
   OPENAI_API_KEY=your-openai-key
   GITHUB_ACCESS_TOKEN=your-github-token
   ```

   The GitHub token is optional for small public repositories. You need it for private repositories, and for larger ones because GitHub limits requests made without a token.

5. Start the application by running `npm run dev`.

## Usage

Change `REPO` and `QUESTION` at the top of `src/app.ts` to pick the repository and what to ask about it.

The first run downloads the repository's text files, splits them into chunks and saves a searchable index in `.cache/repo-index.json`. Later runs reuse that index to save time and OpenAI credit. Changing `REPO` rebuilds it. If the repository itself has changed, delete the `.cache` folder to pick up the new code.

## Scripts

| Command | What it does |
| --- | --- |
| `npm run dev` | Runs the TypeScript source directly |
| `npm run build` | Compiles to `dist` |
| `npm start` | Runs the compiled version, after a build |
| `npm test` | Runs the tests, with no API keys or network needed |
| `npm run typecheck` | Checks the types without compiling |

## Contributing

Contributions are welcome! If you have any suggestions, improvements, or bug fixes, please submit a pull request. Ensure that your changes align with the repository's coding standards.

## License

This project is licensed under the [MIT License](LICENSE).

## Contact

If you have any questions or inquiries, feel free to contact the repository owner via email or submit an issue in the GitHub repository.

Happy coding!



