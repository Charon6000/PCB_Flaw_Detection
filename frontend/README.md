# PCB Flaw Detection - interfejs użytkownika

Frontend aplikacji do wykrywania wad płytek PCB, zbudowany w [Next.js](https://nextjs.org) (React, React-Bootstrap).

## Uruchomienie

```bash
npm install
npm run dev
```

Aplikacja działa pod `http://localhost:3000`. Wymaga Node.js 20.9 lub nowszego.

## Połączenie z backendem

Interfejs wysyła każde zdjęcie metodą `POST` na adres z `NEXT_PUBLIC_API_URL` (domyślnie `http://127.0.0.1:5000/`, wzór w `.env.example`) w polu formularza `files`. Przed użyciem uruchom backend (Flask) z folderu `backend/`. Opis jest w głównym [README](../README.md).

## Skrypty

- `npm run dev` - serwer deweloperski
- `npm run build` - build produkcyjny
- `npm run start` - uruchomienie buildu produkcyjnego
- `npm run lint` - ESLint
