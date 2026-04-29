import './globals.css';
export const metadata = {
  title: 'DENT-PICK',
  description: 'Dental Instrument Detection and Robotic Picking using Intelligent Computer Knowledge',
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}